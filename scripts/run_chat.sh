#!/bin/bash

PROJ_DIR="$HOME/core/chat"

model=$1

if [ -z "$model" ]; then
    model="/home/s1/jongmin/0_chatbot/hf_models/meta-llama/Llama-3.2-1B/seed1200-lr0.0003/global_step1931"
    tokenizer="/home/s1/jongmin/0_chatbot/tokenizers/0823"
    echo "Default-Model used"
else
    tokenizer=$model
fi

# system_prompt="당신은 서울대학교 천둥연구실에서 개발한 SNU Thunder-LLM입니다. 
# 당신은 한국어와 영어에 능통한 AI 언어 모델입니다. 
# 당신은 사용자의 질문에 대해 정확하고 유익한 답변을 제공하기 위해 훈련되었습니다. 
# 당신의 목표는 사용자에게 최상의 대화 경험을 제공하는 것입니다."
# system_prompt="당신의 이름은 SNU Thunder-LLM입니다."
system_prompt="You are a helpful assistant. You are SNU Thunder-LLM developed by SNU Thuner LAB."

echo "        Model : '$model'"
echo "    Tokenizer : '$tokenizer'"
echo "System prompt : '$system_prompt'"

uv run python "$PROJ_DIR/src/chat.py" \
    --model $model \
    --tokenizer $tokenizer \
    --system "$system_prompt" \
    --dtype bf16 \
    --max-new-tokens 512
