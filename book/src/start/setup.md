# Setting Up Your Machine

Let's get everything installed and running *before* we explain any of it. Seeing the finished
system answer a question is the best motivation for the chapters that take it apart.

## What you need

| Tool | Version | Why |
|---|---|---|
| Rust | stable (1.85+, edition 2024) | the inference engine |
| Go | 1.22+ | the gateway (we use the 1.22 routing patterns) |
| Python | 3.11+ | the agent and some test scripts |
| Git | any | to get the code and to undo your experiments |
| ~2 GB disk | | the model files |

No GPU is required until Part V.

> [!TIP]
> **Try it: check your toolchain**
>
> ```powershell
> rustc --version; go version; python --version; git --version
> ```

## Get the code and a model

```powershell
git clone https://github.com/hackingsage/inference-engine
cd inference-engine
mkdir models
curl.exe -L -o models/smollm2-360m-instruct-q8_0.gguf https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
```

That's a 386 MB file, and it contains *everything* the model needs: 362 million numbers (the
weights), the vocabulary, and even the chat format. By the end of the next chapter you'll be able to
read every byte of it.

## Build and run the engine

```powershell
cd engine
cargo build --release
.\target\release\engine generate --model ..\models\smollm2-360m-instruct-q8_0.gguf --temperature 0 --prompt "<|im_start|>user`nWhat is the capital of France?<|im_end|>`n<|im_start|>assistant`n"
```

You should see something like:

```text
loaded 32 layers, dim 960, vocab 49152 in 32 ms | ctx 2048 | KV cache 160 MiB | 22 threads
The capital of France is Paris.
[prompt 21 tokens in 1075 ms | 7 tokens at 17.23 tok/s | stop]
```

> [!IMPORTANT]
> **Pause and predict**
>
> The model file is 386 MB, yet it "loaded in 32 ms". That's over 10 GB/s, faster than most SSDs can
> read. What do you think is going on? (We'll find out in the GGUF chapter.)

> [!WARNING]
> **Common mistake: forgetting --release**
>
> `cargo build` without `--release` gives you an unoptimized debug build that is easily **30-50×
> slower** for this kind of number crunching. If you ever see 0.3 tokens per second, this is why.

The weird `` `n `` sequences are PowerShell's way to write a newline inside a string (bash uses
`$'\n'`). The `<|im_start|>` markers are the model's chat format, which gets a chapter of its own later.

## Run the whole stack

Open three terminals.

```powershell
# terminal 1: the engine, now as a server
.\engine\target\release\engine serve --model models\smollm2-360m-instruct-q8_0.gguf
```

```powershell
# terminal 2: the Go gateway
cd server; go run . -model smollm2-360m
```

```powershell
# terminal 3: talk to it like you'd talk to OpenAI's API
curl.exe -N http://127.0.0.1:8080/v1/chat/completions -d '{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Tell me a joke\"}]}'
```

Watch the words arrive one at a time. That's *streaming*, and every piece of it (the tokens leaving
the Rust engine, the Go gateway turning them into Server-Sent Events, `curl` printing them) is
something we'll build.

## Run the tests

Each part of the system has its own tests. Run them all once now, so you know what "green" looks
like before you start changing things:

```powershell
cd engine; cargo test --release; cd ..
cd server; go test ./...; cd ..
python -m unittest discover -s agent/tests -t .
```

## Repository layout

```text
inference-engine/
├── engine/          Rust: the inference engine           (Parts I, II, V)
│   └── src/
│       ├── gguf.rs        model file parser
│       ├── tokenizer.rs   text <-> token ids
│       ├── ops.rs         math kernels
│       ├── model.rs       the transformer
│       ├── generate.rs    sampling and the generation loop
│       ├── server.rs      the engine's TCP protocol
│       └── main.rs        command-line interface
├── server/          Go: the OpenAI-compatible gateway    (Part III)
├── agent/           Python: the agent                    (Part IV)
├── book/            this book (mdBook)
└── models/          model files (not in git)
```

Everything works. Now let's take it apart, starting with [the big picture](big-picture.md).
