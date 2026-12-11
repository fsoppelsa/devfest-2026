# Il tuo LLM non è un microservizio qualsiasi

Materiale del talk **DevFest Bari 2026**, Fabrizio Soppelsa

Le slide sono in [`Slide-vLLM-llmd.pdf`](Slide-vLLM-llmd.pdf). Il titolo è la tesi:
un endpoint HTTP che risponde `200 OK` non è una misura di inferenza. TTFT, TPOT,
coda e pressione della KV cache sono le metriche che contano davvero.

---

## 1. vLLM: quick start

### Installazione

- [Installation (GPU)](https://docs.vllm.ai/en/stable/getting_started/installation/gpu.html): NVIDIA CUDA, AMD ROCm, Intel XPU, build da sorgente, Docker.
- [Installation (overview)](https://docs.vllm.ai/en/latest/getting_started/installation/): tutte le piattaforme supportate.
- [Modelli supportati](https://docs.vllm.ai/en/stable/models/supported_models.html): verificate qui il modello prima di scaricare 20 GB di pesi.

Il percorso più rapido su una macchina con GPU NVIDIA:

```bash
uv venv --python 3.14 --seed
source .venv/bin/activate
uv pip install vllm --torch-backend=auto
vllm download-kernels   # evita la compilazione dei kernel al primo avvio
```

### Inferenza offline (batch)

- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/): `LLM` + `SamplingParams`, il "hello world" dell'engine.
- [Esempi offline](https://github.com/vllm-project/vllm/tree/main/examples/basic/offline_inference): script pronti da eseguire.

### Server compatibile OpenAI

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct     # http://localhost:8000
curl http://localhost:8000/v1/models
```

- [OpenAI-Compatible Server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/): endpoint, chat template, `--api-key`, streaming.
- [Online serving examples](https://docs.vllm.ai/en/stable/examples/basic/online_serving/): client Python con `openai`.
- Il server espone `chat/completions`, `completions`, `models`, `embeddings`: chi ha già un client OpenAI cambia solo `base_url`.

### Capire cosa succede dentro

Queste sono le pagine che rendono leggibile il resto del talk.

- [Architecture overview (V1)](https://docs.vllm.ai/en/stable/design/arch_overview.html): API server, engine core, scheduler, worker. Chi fa cosa e in che ordine.
- [PagedAttention](https://docs.vllm.ai/en/stable/design/paged_attention.html): perché la KV cache è paginata e perché questo cambia il throughput.
- [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching.html): prefissi condivisi riusati tra richieste.
- [Optimization & tuning](https://docs.vllm.ai/en/stable/configuration/optimization.html): chunked prefill (attivo di default in V1), preemption, bilanciamento compute/memory.
- [Speculative decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding.html): quando conviene, quando è solo costo aggiuntivo.

I quattro knob che si toccano per primi, e che nel talk decidono la differenza tra
"funziona" e "serve traffico":

| Flag | Cosa controlla |
|---|---|
| `--gpu-memory-utilization` | quota di VRAM che l'engine può prenotare |
| `--max-model-len` | contesto massimo per richiesta |
| `--max-num-seqs` | richieste concorrenti in un batch |
| `--max-num-batched-tokens` | token per step di scheduling (prefill vs decode) |

- Riferimento completo: [`EngineArgs` / CLI](https://docs.vllm.ai/en/latest/configuration/engine_args.html).

### Misurare, non indovinare

- [Metrics](https://docs.vllm.ai/en/stable/usage/metrics.html): `/metrics` in formato Prometheus, con TTFT, TPOT/ITL, queue depth e KV cache usage.
- [Benchmarking](https://docs.vllm.ai/en/latest/benchmarking/): `vllm bench`, come si costruisce un confronto onesto.
- [GuideLLM](https://github.com/vllm-project/guidellm): carico sintetico con distribuzioni realistiche; è lo strumento usato per i numeri del talk.
- [`benchmarks/`](https://github.com/vllm-project/vllm/tree/main/benchmarks): harness upstream.

Tre regole che valgono più di qualsiasi flag: scartare il warm-up, misurare i
percentili (p95, non la media), e riportare sempre modello, revisione, digest
dell'immagine, hardware e carico insieme al numero.

### Da singolo nodo a produzione

- [vLLM Production Stack](https://github.com/vllm-project/production-stack), con la sua [documentazione](https://docs.vllm.ai/projects/production-stack): router, autoscaling, cache condivisa su Kubernetes.
- [Kubernetes deployment](https://docs.vllm.ai/en/latest/deployment/k8s/): manifest e operator.
- [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension): lo standard su cui si appoggia anche llm-d.

---

## 2. llm-d: dai nodi alla flotta

vLLM ottimizza **un** nodo. llm-d fa in modo che molti nodi si comportino come un
unico servizio: routing KV-aware, disaggregazione prefill/decode, cache a più livelli.

- [Documentazione llm-d](https://llm-d.ai/docs): punto di partenza, versione v1.0.
- [Quickstart](https://llm-d.ai/docs/getting-started/quickstart): deploy end-to-end di una baseline ottimizzata (richiede `kubectl` e `helm`, più un cluster con GPU).
- [Architecture](https://llm-d.ai/docs/architecture): router, model server, disaggregazione, KV cache management, autoscaling.
- [Well-Lit Paths](https://llm-d.ai/docs/well-lit-paths): ricette testate e misurate, non esempi dimostrativi.
  - [Optimized baseline](https://llm-d.ai/docs/well-lit-paths/foundations/optimized-baseline)
  - [Prefill/Decode disaggregation](https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation)
  - [Prefix-cache aware routing](https://llm-d.ai/docs/architecture/router/scheduling)
- [Endpoint Picker (EPP)](https://llm-d.ai/docs/architecture/router/epp): come il router sceglie il pod che risponde.
- [Infrastructure & Environments](https://llm-d.ai/docs/infrastructure) e [Operations](https://llm-d.ai/docs/operations): osservabilità e troubleshooting.
- [Repo e release](https://github.com/llm-d/llm-d), ultima [v1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0). I manifest del workshop hanno dipendenze specifiche del cluster: non sono un'installazione Kubernetes generica.

> llm-d è un progetto CNCF Sandbox, fondato da Red Hat, Google Cloud, IBM Research, CoreWeave e NVIDIA.

---

## 3. Il libro citato

**Chris Fregly, _AI Systems Performance Engineering_. O'Reilly Media, novembre 2025, 1062 pagine.**

- [Pagina O'Reilly](https://www.oreilly.com/library/view/ai-systems-performance/9798341627772/) (per gli abbonati O'Reilly è incluso)
- [Codice, lab e risorse](https://github.com/cfregly/ai-performance-engineering): il repo dell'autore, gratuito e già utile di per sé
- [Chris Fregly su O'Reilly](https://www.oreilly.com/pub/au/7385)

Copre l'intero percorso (GPU, CUDA, PyTorch, training distribuito, inferenza, tuning
full-stack) con la misura come unico giudice. Sono mille pagine: è un consiglio per
chi ha coraggio, non la ricetta per la demo di domani. Se cercate da dove partire:
**capitoli 1 e 2, poi dal 15 al 19**, le parti da cui è nato questo talk.

---

## 4. Da dove iniziare, nell'ordine

1. **Installare vLLM e servire un modello piccolo.** `Qwen2.5-1.5B-Instruct` gira anche su una GPU da 8 GB: è lo stesso approccio del demo su Jetson Orin.
2. **Leggere l'architecture overview.** Sapere che esiste uno scheduler tra la vostra richiesta e la GPU cambia il modo in cui leggete un grafico di latenza.
3. **Guardare `/metrics` sotto carico.** Mandare 32 richieste concorrenti con GuideLLM e osservare la coda salire prima del TTFT.
4. **Toccare due flag.** Cambiare `--max-num-seqs` e rimisurare: il throughput si sposta, la latenza pure. Da qui in poi si ragiona.
5. **Solo allora Kubernetes.** Un pod con vLLM, poi più repliche, poi llm-d. Ogni passo con una metrica prima e una dopo.

Altre letture che aiutano:

- [PagedAttention, Kwon et al., 2023](https://arxiv.org/abs/2309.06180): il paper fondativo, non la descrizione del kernel attuale.
- [Blog vLLM](https://blog.vllm.ai): note di rilascio e deep dive.
- [Slack vLLM](https://slack.vllm.ai): la community risponde più in fretta delle issue.
- [llm-d Blog](https://llm-d.ai/blog)
- [Kubernetes 1.34 e DRA](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/): perché allocare acceleratori sta diventando un problema di API, non di annotation.
