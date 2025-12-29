import glob
import os.path as osp
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension


ROOT_DIR = osp.dirname(osp.abspath(__file__))
include_dirs = [osp.join(ROOT_DIR, "include")]

sources = glob.glob('*.cpp')+glob.glob('*.cu')


setup(
    name='da1',
    version='1.0',
    author='ZackonHuang',
    author_email='hzq23@mails.tsinghua.edu.cn',
    description='Dynamic Topk Attention',
    long_description='Dynamic Topk Attention',
    ext_modules=[
        CUDAExtension(
            name='da1',
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={'cxx': ['-O2'],
                                'nvcc': ['-O2']}
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)