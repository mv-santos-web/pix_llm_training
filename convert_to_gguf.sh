#!/bin/bash

MODEL_DIR="./pix_finetuned"
GGUF_OUTPUT="pix_finetuned.gguf"
QUANT_OUTPUT="pix_finetuned_q4.gguf"

echo "Convertendo para GGUF..."
python llama.cpp/convert-hf-to-gguf.py \
    --outfile $GGUF_OUTPUT \
    $MODEL_DIR

echo "Quantizando para Q4..."
./llama.cpp/quantize \
    $GGUF_OUTPUT \
    $QUANT_OUTPUT \
    q4_0

echo "Conversão concluída!"