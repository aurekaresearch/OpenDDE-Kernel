"""Experimental row residency across residue initialization and recycles.

The public return boundary is still assembled for the frozen confidence and
structural consumers. That remaining assembly is explicit, not a hidden claim
that all feature replication is gone. Internal recycles retain only local rows.
"""
import inspect
import os
from types import MethodType

from .cp_owned_pair_cache import padded_cp_has_empty_rank, ownership,mark,PairRows
from .cp_source_main_pair import template_context


def selected():
    value=os.environ.get('LIFERNEL_CP_OWNED_TRUNK_ROWS','0')
    if value not in ('0','1'):raise ValueError('owned trunk rows must be0 or1')
    if value=='1':
        from .cp_owned_pair_cache import padded_cp_has_empty_rank, selected as owned_pair
        if not owned_pair():raise ValueError('owned trunk requires owned diffusion pair')
    return value=='1'


def template_rows(module,features,z,spec,*,pair_mask=None,triangle_multiplicative='torch',
                  triangle_attention='torch',chunk_size=None):
    import torch
    import torch.nn.functional as F
    if 'template_aatype' not in features or module.n_blocks<1:return 0
    start,end=spec.start,spec.start+spec.length
    mask=z.new_ones((spec.length,spec.n)) if pair_mask is None else pair_mask[start:end]
    normalized=module.layernorm_z(z)
    u=0
    for index in range(features['template_aatype'].shape[0]):
        visibility=features.get('template_visibility_id')
        if visibility is None:
            asym=features['asym_id']
            geometry=asym[start:end,None]==asym[None,:]
        else:
            vis=visibility[index]
            geometry=vis[start:end,None]==vis[None,:]
            token_mask=features.get('template_token_mask')
            if token_mask is not None:
                valid=token_mask[index].bool()
                geometry=geometry&valid[start:end,None]&valid[None,:]
        geometry=geometry.to(device=z.device,dtype=normalized.dtype)
        def pair(name):return features[name][index,start:end].to(device=z.device)
        dgram=pair('template_distogram')*geometry[...,None]*mask[...,None]
        beta=pair('template_pseudo_beta_mask')*geometry*mask
        from opendde.data.constants import STD_RESIDUES_WITH_GAP
        amino=F.one_hot(features['template_aatype'][index],num_classes=len(STD_RESIDUES_WITH_GAP)).to(z.device)
        unit=pair('template_unit_vector')*geometry[...,None]*mask[...,None]
        backbone=pair('template_backbone_frame_mask')*geometry*mask
        fields=torch.cat((dgram,beta[...,None],
            amino[None,:,:].expand(spec.length,-1,-1),
            amino[start:end,None,:].expand(-1,spec.n,-1),unit,backbone[...,None]),dim=-1)
        value=module.linear_no_bias_z(normalized)+module.linear_no_bias_a(fields)
        mark(value,spec)
        _,value=module.pairformer_stack(s=None,z=value,pair_mask=pair_mask,
            triangle_multiplicative=triangle_multiplicative,triangle_attention=triangle_attention,chunk_size=chunk_size)
        u=u+module.layernorm_v(value)
    result=module.linear_no_bias_u(module.relu(u/(1e-7+features['template_aatype'].shape[0])))
    return mark(result,spec)


def _has_constraint_feature(features):
    if not isinstance(features, dict):
        return False
    cf = features.get('constraint_feature')
    if cf is None:
        return False
    if isinstance(cf, dict):
        return any(v is not None for v in cf.values())
    return True


def _validate_trunk_interface(model, original_bound, ordinary_template, *, owned_boundary=False):
    """Validate structural/signature compatibility without brittle source SHA256 locks."""
    if not callable(original_bound):
        raise ValueError('incompatible owned trunk model: missing callable get_pairformer_output')
    required_callables = (
        'input_embedder', 'relative_position_encoding', 'template_embedder',
        'msa_module', 'pairformer_stack', 'layernorm_z_cycle', 'layernorm_s',
        'linear_no_bias_sinit', 'linear_no_bias_zinit1', 'linear_no_bias_zinit2',
        'linear_no_bias_token_bond', 'linear_no_bias_z_cycle', 'linear_no_bias_s',
    )
    missing = [name for name in required_callables if not callable(getattr(model, name, None))]
    if not hasattr(model, 'configs'):
        missing.append('configs')
    if missing:
        raise ValueError(f'incompatible owned trunk model interface; missing/non-callable {missing}')
    configs = model.configs
    if not (hasattr(configs, 'triangle_multiplicative') and hasattr(configs, 'triangle_attention')):
        raise ValueError('incompatible owned trunk configs: missing triangle kernel settings')
    sig = inspect.signature(original_bound)
    supports_grad_last_cycle = False
    try:
        sig.bind({}, 1, None, enable_grad_last_cycle=False)
        supports_grad_last_cycle = True
    except TypeError:
        try:
            sig.bind({}, 1, None)
        except TypeError as exc:
            raise ValueError('incompatible get_pairformer_output signature for owned trunk') from exc
    template = model.template_embedder
    if not hasattr(template, 'n_blocks'):
        raise ValueError('incompatible row Template interface; missing n_blocks')
    for attr in ('layernorm_z', 'linear_no_bias_z', 'linear_no_bias_a',
                 'pairformer_stack', 'layernorm_v', 'linear_no_bias_u', 'relu'):
        if not callable(getattr(template, attr, None)):
            raise ValueError(f'incompatible row Template interface; missing/non-callable {attr}')
    if not callable(ordinary_template):
        raise ValueError('incompatible row Template interface; missing callable forward')
    try:
        inspect.signature(ordinary_template).bind(
            {}, None, None,
            triangle_attention='torch', triangle_multiplicative='torch', chunk_size=None,
        )
    except TypeError as exc:
        raise ValueError('incompatible TemplateEmbedder.forward signature for owned trunk') from exc
    if owned_boundary:
        for attr in ('run_confidence_head', 'run_distogram_contact_stage'):
            if not callable(getattr(model, attr, None)):
                raise ValueError(f'incompatible owned residue boundary model; missing/non-callable {attr}')
    return supports_grad_last_cycle


def install(adapter,model,topology,coordinates):
    import torch
    if not selected():return
    if os.environ.get('OPENDDE_TRUNK_CACHE'):
        raise RuntimeError('owned trunk rows cannot be combined with OPENDDE_TRUNK_CACHE')
    from .cp_owned_confidence_rows import selected as owned_boundary,install_model
    boundary_enabled=owned_boundary()
    original_bound=getattr(model,'get_pairformer_output',None)
    template=getattr(model,'template_embedder',None)
    ordinary_template=getattr(template,'forward',None) if template is not None else None
    supports_grad_last_cycle=_validate_trunk_interface(
        model,original_bound,ordinary_template,owned_boundary=boundary_enabled
    )
    def _call_original(input_feature_dict,N_cycle,chunk_size,enable_grad_last_cycle):
        if supports_grad_last_cycle:
            return original_bound(input_feature_dict,N_cycle,chunk_size,
                                  enable_grad_last_cycle=enable_grad_last_cycle)
        return original_bound(input_feature_dict,N_cycle,chunk_size)
    def template_forward(self,input_feature_dict,z,pair_mask=None,triangle_attention='torch',
                         triangle_multiplicative='torch',chunk_size=None):
        spec=ownership(z)
        if spec is None:return ordinary_template(input_feature_dict,z,pair_mask,
            triangle_attention=triangle_attention,triangle_multiplicative=triangle_multiplicative,chunk_size=chunk_size)
        with template_context(triangle_multiplicative, triangle_attention) as (multiplicative, attention):
            return template_rows(self,input_feature_dict,z,spec,pair_mask=pair_mask,
                triangle_attention=attention,triangle_multiplicative=multiplicative,chunk_size=chunk_size)
    template.forward=MethodType(template_forward,template)
    adapter._attribute_patches.append((template,'forward',ordinary_template))
    ordinary_trunk_with_cache=getattr(model,'_trunk_with_cache',None)
    if callable(ordinary_trunk_with_cache):
        def guarded_trunk_with_cache(self,input_feature_dict,*args,**kwargs):
            if os.environ.get('OPENDDE_TRUNK_CACHE') or _has_constraint_feature(input_feature_dict):
                raise RuntimeError('owned trunk requires unconstrained inference without external trunk cache')
            return ordinary_trunk_with_cache(input_feature_dict,*args,**kwargs)
        model._trunk_with_cache=MethodType(guarded_trunk_with_cache,model)
        adapter._attribute_patches.append((model,'_trunk_with_cache',ordinary_trunk_with_cache))
    def trunk(self,input_feature_dict,N_cycle,chunk_size=None,enable_grad_last_cycle=False):
        if (self.training or torch.is_grad_enabled() or enable_grad_last_cycle
                or os.environ.get('OPENDDE_TRUNK_CACHE')
                or getattr(self,'train_confidence_only',False)
                or getattr(self,'use_constraint_embedder',False)
                or _has_constraint_feature(input_feature_dict)):
            raise RuntimeError('owned trunk requires the reviewed unconstrained inference mode')
        group,rank,size=coordinates(topology)
        n=int(input_feature_dict['token_index'].shape[-1]);tile=(n+size-1)//size
        length=max(0,min(tile,n-rank*tile));start=rank*tile
        if padded_cp_has_empty_rank(n, size):
            return _call_original(input_feature_dict,N_cycle,chunk_size,enable_grad_last_cycle)
        spec=PairRows(n,start,length,rank,size,group)
        s_inputs=self.input_embedder(input_feature_dict,chunk_size=chunk_size)
        s_init=self.linear_no_bias_sinit(s_inputs)
        left=self.linear_no_bias_zinit1(s_init);right=self.linear_no_bias_zinit2(s_init)
        initial=left[start:start+length,None,:]+right[None,:,:]
        relp=input_feature_dict['relp']
        local_relp=relp if ownership(relp)==spec else relp[start:start+length]
        initial=initial+self.relative_position_encoding(local_relp)
        bonds=input_feature_dict['token_bonds'][start:start+length].to(device=initial.device)
        initial=initial+self.linear_no_bias_token_bond(bonds.unsqueeze(-1))
        z=mark(torch.zeros_like(initial),spec);single=torch.zeros_like(s_init)
        for cycle in range(N_cycle):
            z=mark(initial+self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z)),spec)
            if self.template_embedder.n_blocks>0:
                value=self.template_embedder(input_feature_dict,z,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,chunk_size=chunk_size)
                z=mark(z+value,spec)
            z=self.msa_module(input_feature_dict,z,s_inputs,pair_mask=None,
                triangle_multiplicative=self.configs.triangle_multiplicative,
                triangle_attention=self.configs.triangle_attention,chunk_size=chunk_size)
            single=s_init+self.linear_no_bias_s(self.layernorm_s(single))
            single,z=self.pairformer_stack(single,z,pair_mask=None,
                triangle_multiplicative=self.configs.triangle_multiplicative,
                triangle_attention=self.configs.triangle_attention,chunk_size=chunk_size)
            if ownership(z)!=spec:raise RuntimeError('owned trunk lost row placement')
        if owned_boundary():return s_inputs,single,z
        # Explicit legacy-consumer boundary, still to be made CPU/row-owned.
        from opendde_kernel._vendor.opendde_foldcp.training_pair_sharding import make_pair_row_shard_spec,gather_replicated_pair_rows
        placement=make_pair_row_shard_spec(n,group=group)
        padded=torch.nn.functional.pad(z,(0,0,0,0,0,tile-length))
        result=gather_replicated_pair_rows(padded,placement,row_dim=-3,group=group)
        return s_inputs,single,result
    model.get_pairformer_output=MethodType(trunk,model)
    adapter._attribute_patches.append((model,'get_pairformer_output',original_bound))
    if boundary_enabled:install_model(adapter,model)
