"""Dependency-free exact-slot lifecycle contracts, not GPU/numerical tests."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).parents[2] / "src/opendde_kernel/integrations/opendde_diffusion_fusion.py"


def load_uninstall():
    tree = ast.parse(SOURCE.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "uninstall_opendde_diffusion_pair_bias_fusion")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function], type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace[function.name]


class Module:
    def forward(self):
        return "class-original"


class UninstallContract(unittest.TestCase):
    def test_same_module_internal_wrappers_restore_all_original_slots(self):
        uninstall = load_uninstall()
        for scope in ("model", "diffusion"):
            for original_instance in (False, True):
                with self.subTest(scope=scope, original_instance=original_instance):
                    root, child = Module(), Module()
                    previous = lambda: "original-instance"
                    if original_instance:
                        root.forward = previous
                    inner, outer, child_owned = lambda: "fused", lambda: "cleanup", lambda: "child"
                    root.forward, child.forward = outer, child_owned
                    root._lifernel_diffusion_restore_slots_v1 = [
                        (root, original_instance, previous if original_instance else None, inner),
                        (child, False, None, child_owned),
                        (root, True, inner, outer),
                    ]
                    root._lifernel_diffusion_pair_bias_status_v1 = SimpleNamespace(scope=scope)
                    uninstall(root)
                    self.assertNotIn("forward", vars(child))
                    if original_instance:
                        self.assertIs(root.__dict__["forward"], previous)
                    else:
                        self.assertNotIn("forward", vars(root))
                        self.assertEqual(root.forward(), "class-original")

    def test_same_module_internal_wrappers_reject_foreign_top_layer_atomically(self):
        uninstall = load_uninstall()
        for scope in ("model", "diffusion"):
            for replaced in (0, 1):
                with self.subTest(scope=scope, replaced=replaced):
                    root, child = Module(), Module()
                    inner, outer, child_owned = lambda: "fused", lambda: "cleanup", lambda: "child"
                    root.forward, child.forward = outer, child_owned
                    root._lifernel_diffusion_restore_slots_v1 = [
                        (root, False, None, inner), (child, False, None, child_owned),
                        (root, True, inner, outer),
                    ]
                    root._lifernel_diffusion_pair_bias_status_v1 = SimpleNamespace(scope=scope)
                    foreign = lambda: "foreign"
                    (root, child)[replaced].forward = foreign
                    before = tuple(dict(vars(m)) for m in (root, child))
                    with self.assertRaisesRegex(RuntimeError, "ownership changed"):
                        uninstall(root)
                    self.assertEqual(tuple(vars(m) for m in (root, child)), before)

    def test_later_root_or_child_owner_is_preserved_atomically_for_both_scopes(self):
        uninstall = load_uninstall()
        for scope in ("model", "diffusion"):
            for replaced in (0, 1):
                with self.subTest(scope=scope, replaced=replaced):
                    root, child = Module(), Module()
                    root.forward = previous = lambda: "previous-instance"
                    installed_root, installed_child = lambda: "root-fused", lambda: "child-fused"
                    root.forward, child.forward = installed_root, installed_child
                    slots = [(root, True, previous, installed_root), (child, False, None, installed_child)]
                    root._lifernel_diffusion_restore_slots_v1 = slots
                    root._lifernel_diffusion_pair_bias_status_v1 = SimpleNamespace(scope=scope)
                    foreign = lambda: "later-owner"
                    (root, child)[replaced].forward = foreign
                    before = tuple(dict(vars(m)) for m in (root, child))
                    with self.assertRaisesRegex(RuntimeError, "ownership changed"):
                        uninstall(root)
                    self.assertEqual(tuple(vars(m) for m in (root, child)), before)
                    (root, child)[replaced].forward = (installed_root, installed_child)[replaced]
                    uninstall(root)
                    self.assertIs(root.__dict__["forward"], previous)
                    self.assertNotIn("forward", vars(child))
                    self.assertEqual(child.forward(), "class-original")
                    self.assertNotIn("_lifernel_diffusion_restore_slots_v1", vars(root))
                    uninstall(root)  # idempotent after a complete uninstall

    def test_legacy_binding_restores_original_without_new_ownership_claim(self):
        # Earlier bindings have no exact installed-slot receipt. Preserve that
        # compatibility branch separately; do not invent an ownership proof.
        root, child = Module(), Module()
        original = child.forward
        child.forward = lambda: "legacy-fused"
        root._lifernel_diffusion_pair_bias_patches_v1 = [(child, original)]
        root._lifernel_diffusion_release_caches_v1 = lambda: None
        root._lifernel_diffusion_pair_bias_status_v1 = SimpleNamespace(scope="model")
        load_uninstall()(root)
        self.assertIs(child.__dict__["forward"], original)
        self.assertFalse(any(k.startswith("_lifernel_diffusion_") for k in vars(root)))


if __name__ == "__main__":
    unittest.main()
