// Unified multimodal Python->C++/CUDA native engine bridge (small / medium / large).
// Consumes OpenDDE 2.0.0 full-modality feature dicts (protein, RNA, DNA, ligands,
// metal complexes, modified residues) and executes the 1.1.0 C++/CUDA native engine,
// returning raw coordinate/confidence/distogram tensors to Python OpenDDE postprocessing.
//
// Built with LibTorch TORCH_LIBRARY / torch::CustomClassHolder (zero Python.h /
// pybind11 / libtorch_python.so dependency) so the bundled .so extensions are
// CPython-minor-version independent across Python 3.12–3.14.

#include <torch/custom_class.h>
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/DeviceAccelerator.h>
#include <ATen/autocast_mode.h>

#include "geometry.hpp"
#include "recycle.hpp"
#include "embed.hpp"
#include "b76_weights.hpp"

#ifdef MM_FAMILY_SMALL
#include "night.hpp"
#include "b92_expand.hpp"
#include "refine.hpp"
#include "a92_refine.hpp"
#include "a90_embed.hpp"
#include "a70_pair.hpp"
#include "device.inc"
#include "a96.hpp"
#include "b97_device.hpp"
#include "b98.hpp"
#else
#include "b109_expand.hpp"
#include "a90_embed.hpp"
#include "a70_pair.hpp"
#include "device.inc"
#include "a96.hpp"
#ifdef MM_FAMILY_LARGE
#include "retire.hpp"
#endif
#endif

#include "strict.hpp"
#include "bulk70.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

#ifdef MM_FAMILY_SMALL
namespace mm_native_small {
namespace mm_ns = mm_native_small;
#elif defined(MM_FAMILY_MEDIUM)
namespace mm_native_medium {
namespace mm_ns = mm_native_medium;
#else
namespace mm_native_large {
namespace mm_ns = mm_native_large;
#endif

using b66::T;
using b66::Weights;
using b66::need;
using Key = std::string;
using I = int64_t;

// Exact 78-key schema expected from OpenDDE 2.0.0 + prepare_native_fields.
static constexpr std::array<const char*, 78> kExpectedKeys = {
    "token_index", "residue_index", "asym_id", "entity_id", "sym_id", "has_frame",
    "frame_atom_index", "restype", "token_bonds", "bond_mask",
    "ref_pos", "ref_element", "ref_atom_name_chars",
    "ref_space_uid", "ref_mask", "ref_charge", "atom_to_token_idx", "atom_to_tokatom_idx",
    "is_protein", "is_ligand", "is_dna", "is_rna", "modified_res_mask",
    "mol_id", "entity_mol_id", "mol_atom_index",
    "pae_rep_atom_mask", "plddt_m_rep_atom_mask", "distogram_rep_atom_mask",
    "resolution",
    "structural_token_index", "residue_token_group_id", "parent_residue_idx",
    "subtoken_role", "subtoken_role_id", "twin_token_idx", "structural_has_frame",
    "prev_parent_residue_idx", "next_parent_residue_idx", "structural_is_polymer",
    "structural_polymer_type", "structural_seq_pos",
    "atom_to_structural_token_idx", "atom_to_structural_tokatom_idx",
    "structural_distogram_rep_atom_mask", "structural_pae_rep_atom_mask",
    "structural_frame_atom_index",
    "msa", "msa_mask", "deletion_matrix", "deletion_value", "has_deletion",
    "profile", "deletion_mean",
    "prot_unpaired_num_alignments", "prot_unpair_num_alignments",
    "prot_paired_num_alignments", "prot_pair_num_alignments",
    "rna_unpaired_num_alignments", "rna_unpair_num_alignments",
    "rna_paired_num_alignments", "rna_pair_num_alignments",
    "template_restype", "template_aatype", "template_visibility_id", "template_token_mask",
    "template_all_atom_mask", "template_all_atom_positions",
    "template_atom_mask", "template_atom_positions",
    "template_pseudo_beta_mask", "template_backbone_frame_mask",
    "template_distogram", "template_unit_vector",
    "inference_seed",
    "d_lm", "v_lm", "pad_info.mask_trunked",
};

struct AutocastGuard {
    bool prev_en;
    at::ScalarType prev_dt;
    explicit AutocastGuard()
        : prev_en(at::autocast::is_autocast_enabled(at::kCUDA)),
          prev_dt(at::autocast::get_autocast_dtype(at::kCUDA)) {
        at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
        at::autocast::set_autocast_enabled(at::kCUDA, true);
    }
    ~AutocastGuard() {
        at::autocast::set_autocast_dtype(at::kCUDA, prev_dt);
        at::autocast::set_autocast_enabled(at::kCUDA, prev_en);
    }
};

static Key finite_check_hash(const T& x) {
    need(at::isfinite(x).all().item<bool>(), "nonfinite observation");
    return {};
}

static Weights upload_dict(Weights w, at::Device d) {
    for (auto& [k, t] : w) {
        if (!t.is_contiguous()) t = t.contiguous();
        need(!t.requires_grad(), "host input requires grad");
        if (t.device() != d) t = t.to(d);
    }
    return w;
}

static std::string check_family_op(int64_t n, int64_t m, int64_t atoms, int64_t chains, int64_t depth) {
    need(n > 4 && n <= std::numeric_limits<int>::max() &&
         m >= n && m <= 2 * n && m <= atoms &&
         atoms >= n && atoms <= std::numeric_limits<int>::max() &&
         chains >= 1 && chains <= n &&
         depth >= 1 && depth <= 16384,
         "multimodal geometry out of supported bounds");
    ode_request::Shape sh{int(n), int(m), int(atoms), int(chains), {101u, 102u}};
    auto fam = std::string(sh.family());
    (void)sh.sampled_depth(uint64_t(depth));
    return fam;
}

struct NativeEngine : torch::CustomClassHolder {
    Key ckpt_path_;
    Key images_dir_;
    bool loaded_ = false;
    bool poisoned_ = false;
    std::optional<b47::Directory> archive_;
#ifdef MM_FAMILY_SMALL
    compact22::Bank20 stack_bank_;
#else
    a72::Bank20 stack_bank_;
#endif
    Weights embedding_, w_, expander_, refiner_, weights96_, heads_;

    void ensure_device_policy() {
        a84::cuda_ok(cuInit(0), "cuInit");
        auto init = at::empty({1}, at::TensorOptions().device(at::Device(at::kCUDA, 0)));
        (void)init;
        at::globalContext().setFloat32MatmulPrecision("high");
        need(at::globalContext().allowTF32CuBLAS(), "FP32 TF32 GEMM policy");
        a84::stream_policy();
    }

    void poison_and_clear() noexcept {
        poisoned_ = true;
        loaded_ = false;
        embedding_.clear();
        w_.clear();
        expander_.clear();
        refiner_.clear();
        weights96_.clear();
        heads_.clear();
        archive_.reset();
    }

    NativeEngine(std::string ckpt_path, std::string images_dir)
        : ckpt_path_(std::move(ckpt_path)), images_dir_(std::move(images_dir)) {
        ensure_device_policy();
    }

    c10::Dict<std::string, at::Tensor> run_seed(
        const c10::Dict<std::string, at::Tensor>& fields_in,
        int64_t seed_i64,
        int64_t n_i64,
        int64_t m_i64,
        int64_t atoms_i64,
        int64_t chains_i64,
        int64_t depth_i64
    ) {
        need(!poisoned_, "NativeEngine poisoned by prior failure; instantiate a new engine");
        need(seed_i64 >= 0 && seed_i64 <= int64_t(std::numeric_limits<uint32_t>::max()), "seed out of uint32 range");
        need(n_i64 > 4 && n_i64 <= std::numeric_limits<int>::max() &&
             m_i64 >= n_i64 && m_i64 <= 2 * n_i64 && m_i64 <= atoms_i64 &&
             atoms_i64 >= n_i64 && atoms_i64 <= std::numeric_limits<int>::max() &&
             chains_i64 >= 1 && chains_i64 <= n_i64 &&
             depth_i64 >= 1 && depth_i64 <= 16384,
             "multimodal geometry out of supported bounds");

        const uint32_t seed = static_cast<uint32_t>(seed_i64);
        const int n = static_cast<int>(n_i64);
        const int m = static_cast<int>(m_i64);
        const int atoms = static_cast<int>(atoms_i64);
        const int chains = static_cast<int>(chains_i64);
        const int depth = static_cast<int>(depth_i64);

        at::NoGradGuard no_grad;
        ensure_device_policy();
        AutocastGuard amp_guard;
        const auto d = at::Device(at::kCUDA, 0);

        ode_request::Shape shape{n, m, atoms, chains, {seed, seed}};
        const auto expected_fam = Key(shape.family());
#ifdef MM_FAMILY_SMALL
        need(expected_fam == "small", ("expected small family, got " + expected_fam).c_str());
#elif defined(MM_FAMILY_MEDIUM)
        need(expected_fam == "medium", ("expected medium family, got " + expected_fam).c_str());
#else
        need(expected_fam == "large", ("expected large family, got " + expected_fam).c_str());
#endif
        const unsigned sampled = shape.sampled_depth(uint64_t(depth));
        ode_request::Binding20 scope(&shape);
        recycle36::state = {};

        // Strict 78-field schema + geometry + seed consistency validation before touching weights/GPU.
        need(fields_in.size() == kExpectedKeys.size(),
             ("expected 78 fields, got " + std::to_string(fields_in.size())).c_str());
        Weights job_fields;
        for (const char* k : kExpectedKeys) {
            auto it = fields_in.find(std::string(k));
            need(it != fields_in.end(), (std::string("missing required field: ") + k).c_str());
            const auto& v = it->value();
            need(v.defined() && !v.requires_grad(), (std::string("invalid tensor for field: ") + k).c_str());
            auto t = v.detach().is_cpu() ? v.detach().contiguous() : v.detach().cpu().contiguous();
            job_fields.emplace(k, std::move(t));
        }

        const auto& seed_t = job_fields.at("inference_seed");
        need(seed_t.is_cpu() && seed_t.dim() == 0 && seed_t.scalar_type() == at::kLong &&
             seed_t.item<I>() == seed_i64,
             "inference_seed tensor mismatch");
        need(job_fields.at("token_index").dim() == 1 && job_fields.at("token_index").size(0) == n,
             "token_index shape mismatch");
        need(job_fields.at("parent_residue_idx").dim() == 1 && job_fields.at("parent_residue_idx").size(0) == m,
             "parent_residue_idx shape mismatch");
        need(job_fields.at("atom_to_token_idx").dim() == 1 && job_fields.at("atom_to_token_idx").size(0) == atoms,
             "atom_to_token_idx shape mismatch");
        need(job_fields.at("atom_to_structural_token_idx").dim() == 1 &&
             job_fields.at("atom_to_structural_token_idx").size(0) == atoms,
             "atom_to_structural_token_idx shape mismatch");
        need(job_fields.at("msa").dim() == 2 && job_fields.at("msa").size(0) == depth &&
             job_fields.at("msa").size(1) == n,
             "msa shape mismatch");
        {
            const auto& asym = job_fields.at("asym_id");
            need(asym.dim() == 1 && asym.size(0) == n &&
                 asym.min().item<I>() >= 0 && asym.max().item<I>() + 1 == chains,
                 "asym_id range mismatch");
            const auto& parent = job_fields.at("parent_residue_idx");
            need(parent.min().item<I>() >= 0 && parent.max().item<I>() < n,
                 "parent_residue_idx range mismatch");
            const auto& a2t = job_fields.at("atom_to_token_idx");
            need(a2t.min().item<I>() >= 0 && a2t.max().item<I>() < n,
                 "atom_to_token_idx range mismatch");
            const auto& a2st = job_fields.at("atom_to_structural_token_idx");
            need(a2st.min().item<I>() >= 0 && a2st.max().item<I>() < m,
                 "atom_to_structural_token_idx range mismatch");
        }

        // First-time resident weight load (atomically poisoned on any failure to prevent half-init reuse).
#ifdef MM_FAMILY_SMALL
        std::unique_ptr<a88::Trial> owner;
#else
        std::unique_ptr<a108::Session> owner;
#endif
        try {
            std::optional<bulk70::Scope> staged;
            if (!loaded_) {
                archive_.emplace(ckpt_path_.c_str());
                staged.emplace(d);
                auto group = [&](const Key& stem, size_t count) {
                    b76::Keys keys;
                    for (auto& k : archive_->names()) {
                        if (k.starts_with(stem)) keys.push_back(k);
                    }
                    need(keys.size() == count, ("weight group " + stem).c_str());
                    return staged->select(*archive_, keys);
                };
                embedding_ = group("input_embedder.", 93);
                w_ = staged->select(*archive_, b76::aux_names(*archive_));
                expander_ = group("structural_token_expander.", 65);
                refiner_ = group("structural_token_refiner.", 228);
                need(w_.size() == 342, "auxiliary parameters");
            }

#ifdef MM_FAMILY_SMALL
            b83b::Config cfg{images_dir_, unsigned(n), b83b::Mode::Eager,
                             {true, true, true, true, true}, true, a84::device_policy()};
            owner = std::make_unique<a88::Trial>(*archive_, cfg, sampled, &stack_bank_);
#else
            owner = std::make_unique<a108::Session>(*archive_, images_dir_, unsigned(n), sampled, &stack_bank_);
#endif

            if (!loaded_) {
                auto group = [&](const Key& stem, size_t count) {
                    b76::Keys keys;
                    for (auto& k : archive_->names()) {
                        if (k.starts_with(stem)) keys.push_back(k);
                    }
                    need(keys.size() == count, ("weight group " + stem).c_str());
                    return staged->select(*archive_, keys);
                };
                weights96_ = group("diffusion_module.", 768);
                heads_ = group("confidence_head.", 248);
                heads_.merge(group("distogram_head.", 2));
                staged->finish(*archive_, false);
                archive_->authenticate();
                loaded_ = true;
            }
        } catch (...) {
            if (!loaded_) poison_and_clear();
            throw;
        }

        bool finished = false;
        c10::Dict<std::string, at::Tensor> py_out;
        try {
            a96::Net network(weights96_, images_dir_);
#ifdef MM_FAMILY_SMALL
            auto head_driver = std::make_unique<b97::Device>(images_dir_);
            b97::Model confidence(heads_);
#else
            auto& head_driver = owner;
            b111::Model confidence(heads_);
#endif

            at::manual_seed(seed);

            Weights e, f;
            for (auto k : {"atom_to_token_idx", "ref_pos", "ref_charge", "ref_mask", "ref_element",
                           "ref_atom_name_chars", "d_lm", "v_lm", "pad_info.mask_trunked", "restype",
                           "profile", "deletion_mean"}) {
                e.emplace(k, job_fields.at(k));
            }
            for (auto k : {"token_bonds", "msa", "msa_mask", "has_deletion", "deletion_value",
                           "template_aatype", "template_distogram", "template_pseudo_beta_mask",
                           "template_unit_vector", "template_backbone_frame_mask",
                           "template_visibility_id", "template_token_mask"}) {
                f.emplace(k, job_fields.at(k));
            }
            // Avoid copying bitwise positive-zero dummy template_distogram across PCIe.
            {
                auto& dist = f.at("template_distogram");
                if (dist.is_cpu() && dist.is_contiguous() && !dist.requires_grad() &&
                    dist.scalar_type() == at::kFloat && dist.sizes().equals({4, n, n, 39}) &&
                    at::count_nonzero(dist.view(at::kInt)).item<I>() == 0) {
                    dist = at::zeros(dist.sizes(), dist.options().device(d));
                }
            }
            e = upload_dict(std::move(e), d);
            f = upload_dict(std::move(f), d);
            // Build relative positional encoding directly on GPU (avoids 8.7 GiB CPU peak at large N).
            {
                Weights position;
                for (auto k : {"asym_id", "residue_index", "token_index", "entity_id", "sym_id"}) {
                    position.emplace(k, job_fields.at(k).to(d));
                }
                need(f.emplace("relp", b77::relative(position)).second, "duplicate relative input");
            }
            need(f.size() == 13 && f.at("msa").min().item<I>() >= 0 && f.at("msa").max().item<I>() < 32,
                 "MSA tokens");

            // 1. InputEmbedder
#ifdef MM_FAMILY_SMALL
            auto embedded = a90::embed(embedding_, e, n, [&](const T&) {});
#else
            auto embedded = a90::embed<true>(embedding_, e, n, [&](const T&) {});
#endif

            // 2. Trunk (scoped so cycle temporary / non-uniform template projection frees immediately)
            T s, z;
            {
#ifdef MM_FAMILY_SMALL
                owner->check_context();
                owner->passes = owner->progress.commands = owner->progress.aten = owner->progress.local_pairs = 0;
                auto tm = [&](const T& z_in) { return b88::templates(w_, f, z_in); };
                auto msa = [&](T m_in, T z_in) { return b88::msa(w_, std::move(m_in), std::move(z_in), *owner); };
                auto stack = [&](const T& s_in, const T& z_in) {
                    need(owner->progress.complete(owner->passes + 1), "auxiliary coverage");
                    auto y = owner->main.run(s_in, z_in);
                    ++owner->passes;
                    return y;
                };
                std::tie(s, z) = a88::run(w_, f, embedded, job_fields.at("asym_id"), tm, msa, stack, [&](const T&) {});
#else
                owner->assert_owner();
                owner->passes = owner->commands = 0;
                auto submit = [&](const a84::Invocation& op) { owner->launch(op); };
                a105::Cycle<decltype(submit)> ops{owner->plan, submit};
                auto normalize = [&](const T& z_in) {
                    owner->assert_owner();
                    return ops.norm_z(w_, z_in);
                };
                auto tm = [&](const T& z_in) {
                    const bool first_template = !ops.dummy_projection.defined();
#ifdef MM_FAMILY_LARGE
                    if (first_template) need(f.erase("relp") == 1, "relative input lifetime");
#endif
                    auto r = owner->stack.run_template(ops, w_, f, z_in);
#ifdef MM_FAMILY_LARGE
                    if (first_template) {
                        for (const char* key : {"template_distogram", "template_unit_vector",
                                                "template_pseudo_beta_mask", "template_backbone_frame_mask"}) {
                            f.at(key) = job_fields.at(key);
                        }
                        at::accelerator::emptyCache();
                    }
#endif
                    return r;
                };
                auto msa = [&](T m_in, T z_in) {
                    return owner->stack.run_msa(ops, w_, std::move(m_in), std::move(z_in));
                };
                auto stack = [&](T s_in, T z_in) {
                    need(ops.pos == owner->plan.commands.size(), "cycle coverage");
                    auto pair = owner->stack.run(std::move(s_in), std::move(z_in));
                    ++owner->passes;
                    ops.pos = 0;
                    return pair;
                };
                std::tie(s, z) = a88::run(
                    w_, f, embedded, job_fields.at("asym_id"), tm, msa, stack, [&](const T&) {}, normalize);
#endif
            }

            // 3. Structural Token Expander + 12-layer Refiner
#ifndef MM_FAMILY_SMALL
            if (recycle36::adapt()) owner->stack.sync();
            owner->stack.release_workspace();
#endif
            Weights fields;
            for (auto& [key, value] : job_fields) {
#ifdef MM_FAMILY_LARGE
                if (key == "bond_mask") {
                    fields.emplace(key, value);
                    continue;
                }
#endif
                if (key == "inference_seed") fields.emplace(key, value);
                else if (e.contains(key)) fields.emplace(key, e.at(key));
                else if (f.contains(key)) fields.emplace(key, f.at(key));
                else fields.emplace(key, value.to(d));
            }
#ifndef MM_FAMILY_LARGE
            fields.emplace("relp", f.at("relp"));
#endif

#ifdef MM_FAMILY_SMALL
            auto out = b92::run(expander_, fields, embedded, s, z);
            const auto& bias = out.fields.at("structural_pair_attn_bias");
            owner->check_context();
            auto send = [&](const a84::Invocation& op) { owner->refine_issue(op); };
            a92::Refine<decltype(send)> runner{send};
            std::tie(out.s, out.z) = runner.run(refiner_, std::move(out.s), std::move(out.z), bias,
                                                [&](int, const char*, const T&) {});
            b77::drop_residue_only(out.fields);
#elif defined(MM_FAMILY_MEDIUM)
            auto out = b109::run(expander_, fields, embedded, s, z);
            const auto& bias = out.fields.at("structural_pair_attn_bias");
            owner->assert_owner();
            auto send = [&](const a84::Invocation& op) { owner->refine_issue(op); };
            b109::Refine<decltype(send)> runner{send};
            std::tie(out.s, out.z) = runner.run(refiner_, std::move(out.s), std::move(out.z), bias,
                                                [&](int, const char*, const T&) {});
            b77::drop_residue_only(out.fields);
#else
            auto out = b109::pending(expander_, fields, embedded, s, z);
            retire::release(e, f, fields, out.fields);
            at::accelerator::emptyCache();
            const auto& bias = out.fields.at("structural_pair_attn_bias");
            owner->assert_owner();
            auto send = [&](const a84::Invocation& op) { owner->refine_issue(op); };
            b109::Refine<decltype(send)> runner{send};
            std::tie(out.s, out.z) = runner.run(refiner_, std::move(out.s), std::move(out.z), bias,
                                                [&](int, const char*, const T&) {});
#endif
            at::accelerator::emptyCache();

            // 4. Diffusion (25 steps x 5 samples)
            auto coordinates = a96::run(network, out, finite_check_hash, false);
            out = b77::Result{};
            at::accelerator::emptyCache();
            need(coordinates.sizes().equals({5, atoms, 3}), "diffusion shape");

            // 5. Confidence Head + Distogram Head
#ifdef MM_FAMILY_SMALL
            owner->check_context();
            auto predictions = confidence.run(fields, embedded, s, z, coordinates, *head_driver);
            head_driver->complete(1);
            head_driver->close();
#elif defined(MM_FAMILY_LARGE)
            owner->assert_owner();
            auto predictions = confidence.run(fields, embedded, s, std::move(z), coordinates, *head_driver);
            head_driver->complete(1);
#else
            owner->assert_owner();
            auto predictions = confidence.run(fields, embedded, s, z, coordinates, *head_driver);
            head_driver->complete(1);
#endif
            need(predictions.size() == 5, "prediction head count");
            for (const auto& [k, t] : predictions) {
                bool fin = at::isfinite(t).all().item<bool>();
                need(fin, ("nonfinite head " + k).c_str());
                py_out.insert(k, t);
            }
            py_out.insert("coordinate", coordinates);

            network.close();
#ifdef MM_FAMILY_SMALL
            owner->close(true);
#else
            owner->close();
#endif
            if (const auto choice = recycle36::options()) {
                const auto& schedule = recycle36::state;
                need(schedule.completed == 1 && schedule.calls == 1 &&
                     schedule.count == schedule.depth[0] && schedule.executed_heads > 0,
                     "missing per-seed attention counters");
                std::fprintf(stdout, "MMOPTIONS %u %u %u %u\n", seed, choice,
                             schedule.depth[0], schedule.executed_heads);
                std::fflush(stdout);
            }
            finished = true;
        } catch (...) {
            if (!finished) {
                try {
                    if (owner) {
#ifdef MM_FAMILY_SMALL
                        if (!owner->closing) owner->close(false);
#else
                        if (!owner->closing) owner->close();
#endif
                    }
                } catch (...) {}
            }
            poison_and_clear();
            throw;
        }
        return py_out;
    }
};

}  // namespace mm_native_<family>

#ifdef MM_FAMILY_SMALL
TORCH_LIBRARY(mm_small, m) {
    m.def("check_family(int n, int m, int atoms, int chains, int depth) -> str",
          &mm_native_small::check_family_op);
    m.class_<mm_native_small::NativeEngine>("NativeEngine")
        .def(torch::init<std::string, std::string>())
        .def("run_seed", &mm_native_small::NativeEngine::run_seed);
}
#elif defined(MM_FAMILY_MEDIUM)
TORCH_LIBRARY(mm_medium, m) {
    m.def("check_family(int n, int m, int atoms, int chains, int depth) -> str",
          &mm_native_medium::check_family_op);
    m.class_<mm_native_medium::NativeEngine>("NativeEngine")
        .def(torch::init<std::string, std::string>())
        .def("run_seed", &mm_native_medium::NativeEngine::run_seed);
}
#else
TORCH_LIBRARY(mm_large, m) {
    m.def("check_family(int n, int m, int atoms, int chains, int depth) -> str",
          &mm_native_large::check_family_op);
    m.class_<mm_native_large::NativeEngine>("NativeEngine")
        .def(torch::init<std::string, std::string>())
        .def("run_seed", &mm_native_large::NativeEngine::run_seed);
}
#endif
