# Distributed Training Survey

This article surveys how other popular Deep Learning frameworks do distributed training.

Solutions
- A different `*.py` for local / distributed training
- New custom operators
- Patch TensorFlow, use gRPC + MPI instead of gRPC only: https://github.com/baidu-research/tensorflow-allreduce/blob/master/tensorflow/contrib/mpi/README.md