# 旧跟踪结果：无效，不作实验依据

此处只保留旧 CSV、JSON 和关键帧供审计。旧脚本逐张读入不同路径的 JPEG，
未启用 Ultralytics 的 tracker 状态延续，导致 ByteTrack 跨帧重置，
轨迹 ID 会被重复使用。旧 MOTA、IDF1、ID switches 及阈值对比不应作为
真实跟踪结果引用。请使用新的 `scripts/tracking_eval.py` 后在
`results/tracking_runs/` 查看经 TrackEval 重算的结果。
