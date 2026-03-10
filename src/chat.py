# local_chat.py
import argparse
import json
import os
import sys
import threading
import locale

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from prompt_toolkit import prompt
from prompt_toolkit.patch_stdout import patch_stdout


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="모델 디렉토리(로컬 경로)")
    p.add_argument("--tokenizer", type=str, default=None, help="토크나이저 경로(미지정 시 --model)")
    p.add_argument("--system", type=str, default="You are a helpful assistant.", help="초기 system 프롬프트")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--no-stream", action="store_true", help="스트리밍 비활성화")
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--debug-encoding", action="store_true", help="stdin/stdout encoding 정보 출력")
    return p.parse_args()


def ensure_chat_template(tokenizer, tokenizer_path):
    if getattr(tokenizer, "chat_template", None):
        pass
    elif tokenizer_path and os.path.exists(f"{tokenizer_path}/chat_template.jinja"):
        with open(f"{tokenizer_path}/chat_template.jinja", "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()
    else:
        raise ValueError(
            "This tokenizer does not have a chat template. "
            "Please use a model with a built-in chat template or provide chat_template.jinja."
        )

    if len(tokenizer.chat_template) < 100:
        print("[[Chat Template]]")
        print(tokenizer.chat_template)
        raise ValueError("Chat template is too short. Please check the template file.")


def get_torch_dtype(dtype_str):
    mapping = {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    return mapping[dtype_str]


def print_encoding_info():
    print("stdin encoding :", sys.stdin.encoding)
    print("stdout encoding:", sys.stdout.encoding)
    print("preferred      :", locale.getpreferredencoding(False))


def read_user_input():
    try:
        with patch_stdout():
            text = prompt("\nYou > ")
        return text.strip()
    except UnicodeDecodeError as e:
        print(f"\n[입력 디코딩 오류] {e}")
        print("[힌트] 한글 조합 중 백스페이스로 인해 터미널 입력 버퍼가 깨진 것 같아. 다시 입력해줘.")
        return None
    except (KeyboardInterrupt, EOFError):
        raise


def save_messages(messages, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(messages, ensure_ascii=False) + "\n")


def generate_non_stream(model, tokenizer, inputs, prompt_text, gen_kwargs):
    outputs = model.generate(**inputs, **gen_kwargs)
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if full.startswith(prompt_text):
        gen_only = full[len(prompt_text):]
    else:
        input_len = inputs["input_ids"].shape[1]
        gen_ids = outputs[0][input_len:]
        gen_only = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return gen_only.strip()


def generate_stream(model, tokenizer, inputs, gen_kwargs):
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    gen_kwargs = {**gen_kwargs, "streamer": streamer}

    exc_holder = {"exc": None}

    def _worker():
        try:
            model.generate(**inputs, **gen_kwargs)
        except Exception as e:
            exc_holder["exc"] = e

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    print("Assistant >", end=" ", flush=True)
    acc = []

    try:
        for piece in streamer:
            acc.append(piece)
            print(piece, end="", flush=True)
        print()
    finally:
        t.join()
        sys.stdout.flush()

    if exc_holder["exc"] is not None:
        raise exc_holder["exc"]

    return "".join(acc).strip()


def main():
    args = parse_args()

    if args.debug_encoding:
        print_encoding_info()

    dtype = get_torch_dtype(args.dtype)

    # Load tokenizer
    tok_path = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(
        tok_path,
        use_fast=True,
        trust_remote_code=True,
    )
    ensure_chat_template(tokenizer, tok_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype=dtype,
        trust_remote_code=True,
    )
    model.eval()

    messages = [{"role": "system", "content": args.system}]

    print("✅ Ready. 명령어: /history, /reset, /system ...문구, /save path.jsonl, /exit")

    while True:
        try:
            user = read_user_input()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if user is None:
            continue
        if not user:
            continue

        if user.startswith("/history"):
            for x in messages:
                role = x["role"]
                content = x["content"]
                print(f"[{role}] {content}")
            continue

        if user.startswith("/exit"):
            break

        if user.startswith("/reset"):
            messages = [{"role": "system", "content": args.system}]
            print("🔄 대화를 초기화했습니다.")
            continue

        if user.startswith("/system"):
            sysmsg = user[len("/system"):].strip()
            if sysmsg:
                messages = [{"role": "system", "content": sysmsg}]
                print("🛠 system 메시지를 업데이트했습니다.")
            else:
                print("현재 system:", messages[0]["content"])
            continue

        if user.startswith("/save"):
            path = user[len("/save"):].strip() or "chat_log.jsonl"
            save_messages(messages, path)
            print(f"💾 저장됨: {path}")
            continue

        messages.append({"role": "user", "content": user})

        prompt_text = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        gen_kwargs = dict(
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        try:
            if args.no_stream:
                gen_only = generate_non_stream(model, tokenizer, inputs, prompt_text, gen_kwargs)
                print(f"Assistant > {gen_only}")
            else:
                gen_only = generate_stream(model, tokenizer, inputs, gen_kwargs)

            messages.append({"role": "assistant", "content": gen_only})

        except KeyboardInterrupt:
            print("\n[중단됨] 생성이 중단되었습니다.")
        except Exception as e:
            print(f"\n[생성 오류] {type(e).__name__}: {e}")
            # 직전 user 메시지는 남겨두고, assistant는 append하지 않음
            continue


if __name__ == "__main__":
    main()