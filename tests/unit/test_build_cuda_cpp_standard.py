"""The release builder and lazy SM80 loader must satisfy modern ATen headers."""
import ast
from pathlib import Path
import unittest

class BuildStandardTests(unittest.TestCase):
    def test_header_requirement_without_importing_torch(self):
        source=Path(__file__).parents[2]/'scripts/build_cuda_extension.py'
        tree=ast.parse(source.read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cxx_standard')
        scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
        choose=scope['cxx_standard']
        for value in ('2.12.0+cu130','2.14.1','2.14.0a0+git'):
            self.assertEqual(choose(value),'-std=c++17')
        for value in ('2.15.0+cu132','2.15.0a0+git','2.16.1','3.0.0'):
            self.assertEqual(choose(value),'-std=c++20')
        for call in ast.walk(tree):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='load':
                for key in ('extra_cflags','extra_cuda_cflags'):
                    values=next(kw.value for kw in call.keywords if kw.arg==key)
                    self.assertTrue(any(isinstance(n,ast.Name) and n.id=='standard' for n in ast.walk(values)))

if __name__=='__main__':unittest.main()
