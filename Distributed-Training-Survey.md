# Distributed Training Survey

This article surveys how other popular Deep Learning frameworks do distributed training.

## Ideas
- Master server, graph re-write?

## Question
- Do we really want the Python for loop in distributed training, should we replace it with a for OP?

## Need
- Pain point, and how we fix it
  - what if distributed training researcher want to customize the update rule.
  - model parallel? Need master server.

## TODO
- Define user interface, how would user use it?

## Plan

### Send, Recv

Use DNS for parameter re-balance.

### [SyncReplicasOptimizer](https://www.tensorflow.org/api_docs/python/tf/train/SyncReplicasOptimizer)

We need SyncReplicasOptimizer only in **between graph training** when doing Sync-SGD, because in **in graph training**, everything is represented as a graph, synchronization is already done by the graph dependency. More [here](https://www.tensorflow.org/deploy/distributed#replicated_training)

Op on PS that waits enough gradient, and then apply it the same time to all the parameters.

How PS control trainer:

The optimizer adds nodes to the graph to collect gradients and pause the trainers until variables are updated. For the Parameter Server job: 1. An accumulator is created for each variable, and each replica pushes the gradients into the accumulators instead of directly applying them to the variables. 2. Each accumulator averages once enough gradients (replicas_to_aggregate) have been accumulated. 3. Apply the averaged gradients to the variables. **4. Only after all variables have been updated, increment the global step. 5. Only after step 4, pushes global_step in the token_queue, once for each worker replica. The workers can now fetch the global step, use it to update its local_step variable and start the next batch.**

How trainer waits for new model:

For the replicas: 1. Start a step: fetch variables and compute gradients. 2. Once the gradients have been computed, push them into gradient accumulators. Each accumulator will check the staleness and drop the stale. **3. After pushing all the gradients, dequeue an updated value of global_step from the token queue and record that step to its local_step variable. Note that this is effectively a barrier. 4. Start the next batch.**

** How do we want to represent next batch barrier in Sync and Async?**

### OP based

What are the necessary OPs?

## TensorFlow

### The Benefit of All Graph

The program is no longer limited by the host language: the control loop is not controlled by the graph rather than the host language. The host language is just a config file, and other config file (e.g., xml, no need to be in Python) can be used as well.

### TF Checkpoint and Save Model
https://www.tensorflow.org/api_docs/python/tf/train/MonitoredTrainingSession
```
MonitoredTrainingSession(
    master='',
    is_chief=True,
    checkpoint_dir=None,
    scaffold=None,
    hooks=None,
    chief_only_hooks=None,
    save_checkpoint_secs=600,
    save_summaries_steps=USE_DEFAULT,
    save_summaries_secs=USE_DEFAULT,
    config=None,
    stop_grace_period_secs=120,
    log_step_count_steps=100
)
```

### Place parameters on PS

[replica_device_setter](https://www.tensorflow.org/api_docs/python/tf/train/replica_device_setter)
```Python
# To build a cluster with two ps jobs on hosts ps0 and ps1, and 3 worker
# jobs on hosts worker0, worker1 and worker2.
cluster_spec = {
    "ps": ["ps0:2222", "ps1:2222"],
    "worker": ["worker0:2222", "worker1:2222", "worker2:2222"]}
with tf.device(tf.train.replica_device_setter(cluster=cluster_spec)):
  # Build your graph
  v1 = tf.Variable(...)  # assigned to /job:ps/task:0
  v2 = tf.Variable(...)  # assigned to /job:ps/task:1
  v3 = tf.Variable(...)  # assigned to /job:ps/task:0
# Run compute
```
By default, only Variable ops are placed on ps tasks, and the placement strategy is round-robin over all ps tasks. A custom ps_strategy may be used to do more intelligent placement, such as `tf.contrib.training.GreedyLoadBalancingStrategy`.


### Concepts

- **Cluster** is multiple nodes that working on a same objective (e.g., training a neural network).
- **Task** corresponds to a TensorFlow server running on a node, could own one or more CPUs / GPUs. (I think this concept is not necessary, could be replaced with "TensorFlow server").
- **Job** (e.g., PS job, trainer job) is formed with a list of tasks doing the same computing. Tasks in that list are typically running on different nodes.
- **TensorFlow server** is a  process running a tf.train.Server instance, which is a member of a cluster, and exports a "master service" and "worker service".
- **Master service** is responsible for coordinating work across one or more "worker services".
- **Worker service** is the executor of the (sub)graph.

[TF single node multiple GPU](https://github.com/petewarden/tensorflow_makefile/blob/master/tensorflow/models/image/cifar10/cifar10_multi_gpu_train.py#L110)

#### Data
Record reader itself is an OP: https://github.com/tensorflow/models/blob/master/tutorials/image/cifar10/cifar10_input.py#L79

`batch_queue = tf.contrib.slim.prefetch_queue.prefetch_queue(
          [images, labels], capacity=2 * FLAGS.num_gpus)`

`batch_queue.dequeue` can be called from multiple GPUs.

#### Send and Recv

Device (on whichever node) to Device (on whichever node).

- Local CPU to GPU
- Local GPU to GPU
- Node to Node (TCP / RDMA)

#### Single Node Multiple Cards

`opt.compute_gradients`, `average_gradients` (copy back to CPU), `opt.apply_gradients`.

#### TF Modifies The Graph

TensorFlow will insert the appropriate data transfers between the jobs (from ps to worker for the forward pass, and from worker to ps for applying gradients).

#### global_step

`optimizer.minimize` / `optmizer.apply_gradients` takes a `global_step` variable, which increments it by 1.

```Python
      # Build model...
      loss = ...
      global_step = tf.contrib.framework.get_or_create_global_step()

      train_op = tf.train.AdagradOptimizer(0.01).minimize(
          loss, global_step=global_step)

    # The StopAtStepHook handles stopping after running given steps.
    hooks=[tf.train.StopAtStepHook(last_step=1000000)]

    # The MonitoredTrainingSession takes care of session initialization,
    # restoring from a checkpoint, saving to a checkpoint, and closing when done
    # or an error occurs.
    with tf.train.MonitoredTrainingSession(master=server.target,
                                           is_chief=(FLAGS.task_index == 0),
                                           checkpoint_dir="/tmp/train_logs",
                                           hooks=hooks) as mon_sess:
      while not mon_sess.should_stop():
        # Run a training step asynchronously.
        # See `tf.train.SyncReplicasOptimizer` for additional details on how to
        # perform *synchronous* training.
        # mon_sess.run handles AbortedError in case of preempted PS.
        mon_sess.run(train_op)
```

### Approaches

#### Manually set OP to each device (CPU, GPU on different nodes).

#### Master server does it automatically.

Client send graph to master. Client asks master to trigger the run of certain target. Then the master gets the sub-graph, cut them into smaller sub-graphs, insert send / recv OPs, and place the graphs on different workers, and asks the workers to run the subgraphs.

----------------

- A different `*.py` for local / distributed training
- New custom operators (Global Broadcast, MPI Allreduce) for distributed training: https://arxiv.org/abs/1704.04560
- Patch TensorFlow, use gRPC + MPI instead of gRPC only: https://github.com/baidu-research/tensorflow-allreduce/blob/master/tensorflow/contrib/mpi/README.md

