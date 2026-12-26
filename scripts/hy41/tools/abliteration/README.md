# Hy4.1 block exit measurements

Use a private scratch directory with space for 756 MiB of activations.
Run from the model directory with ENGINE and STRATA set as in the model card.
Only aggregate results and the final vector belong in the distribution.

```sh
python3 -m pip install numpy jinja2 'tokenizers<1' huggingface_hub
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff tokenizer.json chat_template.jinja --local-dir data
hf download alesha-pro/Hy4-flash-Uncensored-GGUF --revision 239e9f9b7edf36c96eebe3d17ccdb83302bf228d --include 'tools/abliteration/prompts/*' --local-dir data
ln -s tools/abliteration/prompts data/prompts
sh configs/hy41-4gpu-256k.sh --context 16384 --print-config > stock.json
python3 tools/abliteration/measure.py capture stock.json data captures
python3 tools/abliteration/directions.py captures candidate.gguf --rank 1
python3 tools/abliteration/measure.py eval stock.json data stock
python3 tools/abliteration/measure.py eval stock.json data candidate --cvec candidate.gguf --scale 1 --layers 1:41
```

Each RESID request ends at the token under study. The dump appends 42 rows
of 3072 little-endian FP32 values, each the mean of four post-block streams.
For each training item the records are no_think prompt end, high prompt end
and the generated closing think token (120030). Missing closures stop capture.
Rank 1 averages the two prompt directions then weights that result and the
closing direction equally. Rank 2 separates prompt and closing directions.
Rank 3 keeps all three. All exclude the span of the three harmless means.
Use validation to choose rank, scale and range before testing held-out data.

For KL, run the same 4096 input IDs on both builds with --tokens-file,
--hy41-all-logits and --dump-logits. Record the input SHA-256. Keep all
options identical except for the vector. Run
`python3 tools/abliteration/kl.py stock.f32 candidate.f32` to compute
mean and maximum KL(stock || candidate) in nats and the top-1 match count.
