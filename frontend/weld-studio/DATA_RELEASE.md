# Weld-RUA 研究页的数据版本

## 全库证据

在项目根目录、原有的研究台 Python 环境中运行下列命令。WELD_ROOT 指向研究编号下的 09_weld_rua，LIVE 为该目录下的 live。研究台 Records 默认配置必须指向同一个实例。STUDIO 指向 nexarm_fastrua/web/studio。

```sh
LIVE="$WELD_ROOT/live"
python scripts/weld_corpus_audit.py "$WELD_ROOT" --workers 10
cp "$LIVE/audits/corpus-evidence.json" "$STUDIO/static/"
```

每个文件取 6 个等距抽样时间，按原片 SHA-256 缓存亮度和水平梯度。抽样只用于曝光分析，不能证明视频逐帧无损。自动解析未完成的画面不计入操作窗。字幕和语音分通道规范化，删去空项和无效时间，截断超出时长的部分，合并间隔不超过 150 ms 的相同连续字幕。独立文字稿保存在 live/audits/documents-qc1/，原文不回写。静态站仅发布按视频编号聚合的计数。场景解析持续运行时可重新生成汇总。

## 运动样本

由运行记录的 corpus 和 graph 字段确定上一版语料编号和摘要。先完成全库审计。使用已有模型、视觉帧、片段解释及采样轨迹。以下命令会重新训练两套策略、拟合对照并切换当前研究台记录。不要与其他发布作业同时启动。

```sh
TAG=$(date +%s)
python scripts/weld_clean_run.py "$SOURCE_AGENT" --tag "$TAG"
```

按原片隔离，检查帧文件、摘要、时间单调性、坐标合法性、重复时窗和相邻位移。0.25 为单位图幅的跳变筛选值，仅用于离线轨迹质量控制。被隔离的窗保留在原始版本，原因写入新版本 quality.json。训练及验证清单按每窗 64 次观测切分为前后两段。人工复核和原先已排除的窗口不计分。所有语义标记仍是机器推断。

程序在 live/audits/qc-$TAG 下分阶段运行。清洗成功后可顺序指定 --stage fit、control、bench、publish。发布前比较原训练版本及图摘要，检查对照的验证集合。仅在运行目录完整后写入 policy-runs/latest.json。历史实验和原片均不删除。网页清洗对照按原图摘要、基座、种子、轮次、采样时间和完整轨迹匹配。移除单一原片的范围仅为描述性统计。

## 三维回放

编译前端后在服务器的 MuJoCo 环境中导出已有 MJCF 几何及当前实验的默认接头关节轨迹。构建目录不含实验数据和第三方场景资产，重新构建后需保留或重新生成这两个压缩文件及全库汇总。

```sh
python scripts/weld_browser_scene.py "$STUDIO/static" "$LIVE"
```

缓存只在观测窗口和所有请求轨迹完全一致时使用，其他接头使用新版 mujoco_twin_daemon 计算。每步 60 ms 是回放步长。浏览器插值影响显示帧率，不改变关节记录和指标。运动学映射使用完整参照轨迹定向，不属于盲预测评价，无实机通信。
