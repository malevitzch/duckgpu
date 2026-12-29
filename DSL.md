# DSL

When using programming languages we often have to write code in something that is not the main language of the project. This mostly concerns things such as SQL, grammars, or GPU kernels which require special compilers. This often leads to convoluted build systems and unfriendly developer experience (Flex/Bison is specifically kind of annoying becuase of that).

# Proposed solution

The idea is to embed DSLs in duckling source code directly, via a special, overloaded @dsl decorator (the syntax is the least important part here). A special compiler module would have to be installed in order to process code for that specific DSL. A proposed (example) syntax would be:

```
@dsl(duckernel) {
    kernel sum(...) {
        // code
    }
} => {
    fundecl sum_kernel(...);
}
```

The general idea is that the DSL compiler "promises" certain duckling symbols to be generated. This would not necessarily have to be a textual generation, but could be done through a compiler extension API instead. This is not to say that the extension only generates duckling code, it has to have it's own temporary build directory for byproduct files (like CUDA kernels) and embed itself into the build script. All of this would be hidden from the user, with the @dsl blocks being semantically replaced by the declarations that the DSL promises.
