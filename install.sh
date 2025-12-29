#!/bin/bash

# 激活虚拟环境
conda activate TFnet

# 安装其他 Python 包
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 进入 cuda 文件夹并安装本地的包
cd cuda
pip install . -v

# 安装其他 .whl 文件
pip install *.whl