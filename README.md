# chat

## Installation

...

## Usage

### single-GPU local LLM chat

```bash
thunder-shell -g 1
bash scripts/run.sh [model]
```

- tokenizer, system prompt, max-new-tokens 는 bash script 내부에서 직접 지정

### multi-node, multi-GPU LLM chat : TODO

## Runtime Chat Commands

- `/history` : print chat history
- `/reset` : reset chat history
- `/system TEXT` : update system prompt
- `/save path.jsonl` : save chat history to jsonl file
- `/exit` : exit chat

## Features

- runtime chat commands
- chat template
    - tokenizer 내 정의된 chat template 사용
    - 없으면 chat_template.jinja 파일 참조
    - 없으면 raise error
- streaming generation