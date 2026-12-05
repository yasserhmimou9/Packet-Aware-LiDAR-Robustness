# Security and participant-data boundary

Do not place raw captures, PCDs, participant metadata, embeddings, predictions, credentials
or checkpoints in this candidate. .gitignore is only a convenience; run the release
scanner and inspect the exact staged archive before any future upload. Checkpoint loaders
use historical pickle/torch deserialization; load only trusted approved local checkpoints,
never arbitrary downloaded files. The pinned JS bridge executes only the reviewed decoder
with restricted context; this is not a general untrusted-code isolation guarantee.
Report issues privately to the research team through a verified contact; no email or
security service is invented. No network or acquisition process runs in Levels1/2.
