Compile time - Runtime separation.

What needs to be done?

Compile time - Runtime separation
Module everything, fix interface between modules
Multi-thread executor
ProgramDesc to ExecutionPlan

讨论分工




Immediate:

1.0 Executor take ProgramDesc -> after this multiple thread executor can start.
1.1 Executor take ExecutionPlan -> after this single node multiple GPU can start.

2.0 Attribute use [Attr proto message](https://github.com/PaddlePaddle/Paddle/blob/develop/paddle/framework/framework.proto#L35) only (any C++ trick to make coding easier?):  , currently: -> after this, multiple node can start. (otherwise we can't serialize the program correctly)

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