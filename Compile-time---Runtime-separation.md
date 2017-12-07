Compile time - Runtime separation.

What needs to be done?

Compile time - Runtime separation
Module everything, fix interface between modules
Multi-thread executor
ProgramDesc to ExecutionPlan

讨论分工




Immediate:

### Milestone 1
1 C++ Executor take ProgramDesc

  After this multiple thread executor can start: need ProgramDesc as the entity to schedule OPs to the thread pool, not ProgramDescBind. Eventually we will change to ExecutionPlan, ProgramDesc is similar to ExecutionPlan, but ProgramDescBind is too different from ExecutionPlan.

1. change C++ Executor to take ExecutionPlan

    After this single node multiple GPU can start.

1. C++ multiple thread Executor

1. simple C++ planner

    Just place everything on CPU / GPU-0

1. Modular Python Executor

    [code](https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/v2/fluid/executor.py#L92):
    ```Python
    # implement local Python executor first, remote Python executor later.
    def run(program):
      plan = planner.plan(program, local_devices)
      fetch_vars = cpp_executor.run(plan, g_scope)
      return fetch_vars
    ```

1. single node multiple GPU planner


### Milestone 2

1. Attribute use [Attr proto message](https://github.com/PaddlePaddle/Paddle/blob/develop/paddle/framework/framework.proto#L35) only (any C++ trick to make coding easier?):  , currently: -> after this, multiple node can start. (otherwise we can't serialize the program correctly)

    ```text
    $ cd paddle/paddle
    
    # use ack-grep on linux
    $ ack 'Attr<' |sed 's/Attr</|/' |awk -F'|' '{print $2}'|sed 's/>(/|/' |awk -F'|' '{print $1}'|sort|uniq
    AttrType
    T
    bool
    float
    framework::BlockDescBind *
    int
    int32_t
    size_t
    std::string
    std::vector<int>
    std::vector<std::string>
    ```

1. multiple node planner