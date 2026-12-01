"""Dependency-free GC controls of actual cache-owner expressions."""
import ast
import gc
from pathlib import Path
from types import SimpleNamespace
import unittest
import weakref

SOURCE = Path(__file__).parents[2] / "src/opendde_kernel/integrations/opendde_diffusion_fusion.py"


class Parameter:
    pass


class SourceReferenceContract(unittest.TestCase):
    def setUp(self):
        self.tree = ast.parse(SOURCE.read_text())

    def expression(self, node, namespace):
        return eval(compile(ast.fix_missing_locations(ast.Expression(body=node)), str(SOURCE), "eval"), namespace)

    def test_legacy_primitives_and_detached_outputs_do_not_keep_source_alive(self):
        parameter = Parameter()
        watch = weakref.ref(parameter)
        owner = SimpleNamespace(signature=(id(parameter), 42, 0), packed=object())
        del parameter
        gc.collect()
        self.assertIsNone(watch())  # frozen legacy negative control
        self.assertTrue(owner.signature)

    def test_actual_packed_owner_assignment_retains_until_rebuild(self):
        weights = next(node for node in self.tree.body if isinstance(node, ast.ClassDef) and node.name == "_TokenBlockWeights")
        assignment = next(node for node in ast.walk(weights) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Attribute) and target.attr == "source_parameters" for target in node.targets))
        parameter = Parameter()
        watch = weakref.ref(parameter)
        current = [parameter]
        block = SimpleNamespace(parameters=lambda: tuple(current))
        owner = SimpleNamespace(source_parameters=self.expression(assignment.value, {"block": block}))
        current[0] = Parameter()
        del parameter
        gc.collect()
        self.assertIsNotNone(watch())
        owner.source_parameters = self.expression(assignment.value, {"block": block})
        gc.collect()
        self.assertIsNone(watch())

    def test_actual_normalization_and_bias_cache_updates_retain_until_clear(self):
        calls = [node for node in ast.walk(self.tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "update"]
        expressions = [keyword.value for node in calls for keyword in node.keywords if keyword.arg == "source_parameters"]
        self.assertEqual(len(expressions), 2)
        for expression in expressions:
            parameter = Parameter()
            watch = weakref.ref(parameter)
            norm = SimpleNamespace(weight=parameter, bias=None)
            current = [parameter]
            namespace = {"_original": SimpleNamespace(__self__=norm),
                         "module_self": SimpleNamespace(parameters=lambda: tuple(current))}
            cache = {"source_parameters": self.expression(expression, namespace)}
            norm.weight = Parameter()
            current[0] = norm.weight
            del parameter
            gc.collect()
            self.assertIsNotNone(watch())
            cache.clear()  # same operation performed by release_caches
            gc.collect()
            self.assertIsNone(watch())


if __name__ == "__main__":
    unittest.main()
