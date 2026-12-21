# NO-CAP AI — Remote Dataset Access & Streaming Limitations

## 1. Access Modes (`src/data/remote/base.py`)

Three datasets (`coco2017`, `vqa_v2`, `gqa`) are configured as remote Kaggle sources in `configs/datasets.yaml`:

| Mode | Config Value | Default | Behavior |
|---|---|---|---|
| **Strict streaming** | `strict_streaming` | **Yes** | Fetches only required records/media in memory; refuses to download full archives (`.zip`, `.tar`, etc.). |
| **Bounded temporary cache** | `bounded_cache` | No | Explicitly enabled only; stores required shards in `remote.scratch_dir` with LRU eviction (`max_cache_gb: 2`) and disk-space checks. |
| **Existing remote mount** | `existing_mount` | No | Reads from an infrastructure-provided read-only mount without copying into the workspace. |
| **Streaming mirror** | `streaming_mirror` | No | Uses an explicitly configured streaming-compatible source after verifying dataset identity, version, split, IDs, and license. |

## 2. Honest Technical Limitations

1. **Kaggle Archive Packaging**: Kaggle datasets packaged solely as `.zip` or `.tar` archives cannot be byte-range streamed record-by-record by standard Kaggle APIs. When `access_mode: strict_streaming` is active and a remote source only exposes archives, `CocoRemote`, `VqaRemote`, and `GqaRemote` raise `StreamingNotSupportedError` with the exact archive filename and suggested alternatives (`bounded_cache`, `existing_mount`, or `streaming_mirror`).
2. **KaggleHub Behavior**: `kagglehub.load_dataset(...)` is not zero-download streaming; it downloads/caches dataset files locally. NO-CAP AI never executes bare `kagglehub.load_dataset(..., file_path="")` blindly and never claims zero-download streaming where archives are involved.
3. **Compute-Node Connectivity**: Login-node internet access does not guarantee GPU compute-node access. Always verify from the target node:

```bash
python scripts/check_remote_access.py --node-context compute
```

## 3. Authentication & Resilience

- Credentials are read from environment variables (`KAGGLE_USERNAME`, `KAGGLE_KEY`) or `~/.kaggle/kaggle.json` (`KAGGLE_CONFIG_DIR`). Never commit credentials or print raw secrets.
- `RetryPolicy` (`src/data/remote/retry_policy.py`) handles exponential backoff, HTTP `429 Retry-After` headers, request timeouts, and `FailureTracker` / `ResumableState` persistence.
