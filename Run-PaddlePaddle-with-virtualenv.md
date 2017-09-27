1. Login to the dedicated cluster machine.
1. virtual env is installed by the admin: `virtualenv —version`
```
13.1.2
```
1. `virtualenv ~/paddle-train`
```
New python executable in /mnt/home/yaming/paddle-train/bin/python2.7
Also creating executable in /mnt/home/yaming/paddle-train/bin/python
Installing setuptools, pip, wheel...done.
```
1. `cd ~/paddle-train/bin && source activate` (use `deactivate` to exit the virtualenv)
1. Install PaddlePaddle in Python virtual env
- Because the cluster uses a mirrored Pypi index, some package that PaddlePaddle depends is not there, we will download manually.
- `Pip` checks architecture of the `*.whl` file by name, I am not sure why the cluster does not support the manylinux architecture, we will rename the `*.whl` files.
```bash
wget https://pypi.python.org/packages/af/0c/dbe68bb52de57432dfd857ac089be1f5652783859750adfbb0c301ec59d4/paddlepaddle_gpu-0.10.5-cp27-cp27mu-manylinux1_x86_64.whl#md5=3925d29f42c43924f67beaf50fb1dde6
mv paddlepaddle_gpu-0.10.5-cp27-cp27mu-manylinux1_x86_64.whl  paddlepaddle_gpu-0.10.5-cp27-none-any.whl
pip install paddlepaddle_gpu-0.10.5-cp27-none-any.whl
wget https://pypi.python.org/packages/9c/e4/993661ca20c57307561a14180757a7a3cb30c0283f416ff3040dca7d91d3/protobuf-3.1.0-cp27-cp27mu-manylinux1_x86_64.whl#md5=cdefe5c48a6ec2ef7e174209d0dd1e64
mv protobuf-3.1.0-cp27-cp27mu-manylinux1_x86_64.whl protobuf-3.1.0-cp27-none-any.whl
pip install protobuf-3.1.0-cp27-none-any.whl
wget https://pypi.python.org/packages/13/ce/cba8bf82c8ab538d444ea4ab6f4eb1d80340c7b737d7a8d1f08b429fccae/nltk-3.2.2.tar.gz#md5=4cbb8fd444402cf1847c47ff79dcd917
pip install nltk-3.2.2.tar.gz
wget https://pypi.python.org/packages/8b/e7/229a428b8eb9a7f925ef16ff09ab25856efe789410d661f10157919f2ae2/requests-2.9.2-py2.py3-none-any.whl#md5=afecc76f13f3ae5e5dab18ae64c73c84
pip install requests-2.9.2-py2.py3-none-any.whl
wget https://pypi.python.org/packages/eb/7e/27b3b9e26cb64e081799546a756059baf285eb886a771e9d26743876ccbb/scipy-0.19.0-cp27-cp27mu-manylinux1_x86_64.whl#md5=adfa1f5127a789165dfe9ff140ec0d6e
mv scipy-0.19.0-cp27-cp27mu-manylinux1_x86_64.whl scipy-0.19.0-cp27-none-any.whl
pip install scipy-0.19.0-cp27-none-any.whl
wget https://pypi.python.org/packages/d6/82/98063eed7cb9c169c24831539fcf286799368cd89f6fd46d4de0430d1fce/recordio-0.1.4-cp27-cp27mu-manylinux1_x86_64.whl#md5=d2ced7eb6e6215fe1972891f10a0b5cb
mv recordio-0.1.4-cp27-cp27mu-manylinux1_x86_64.whl recordio-0.1.4-cp27-none-any.whl  
pip install recordio-0.1.4-cp27-none-any.whl 
wget https://pypi.python.org/packages/b3/a5/e969e91993badec3b440c4fd144ddaff5cfd4b06f1d29fd75e53f8f3a9a7/numpy-1.13.1-cp27-cp27m-manylinux1_x86_64.whl#md5=7906018278f3471a9a166a3975523ddd
mv numpy-1.13.1-cp27-cp27m-manylinux1_x86_64.whl numpy-1.13.1-cp27-none-any.whl
pip install numpy-1.13.1-cp27-none-any.whl
wget https://pypi.python.org/packages/96/90/4e8328119e5fed3145c737beba63567d5557b1a20ffad453391aba95fbe4/opencv_python-3.3.0.10-cp27-cp27mu-manylinux1_x86_64.whl#md5=8c9d2f8bb89f5000142042c303779f82
mv opencv_python-3.3.0.10-cp27-cp27mu-manylinux1_x86_64.whl opencv_python-3.3.0.10-cp27-none-any.whl 
pip install opencv_python-3.3.0.10-cp27-none-any.whl
```
1. Download test script and run
```
wget https://raw.githubusercontent.com/PaddlePaddle/book/develop/01.fit_a_line/train.py
~/paddle-train/bin$ LD_LIBRARY_PATH=/tools/cudnn-8.0-linux-x64-v5.0-ga/lib64:/tools/cuda-8.0/lib64:$LD_LIBRARY_PATH WITH_GPU=1 python train.py
```
