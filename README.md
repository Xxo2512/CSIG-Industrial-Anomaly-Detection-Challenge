# 融合 INP-Former 与互参考评分的多视角工业异常检测

第七届 CSIG 图像图形技术挑战赛「荣旗科技：复杂工业场景异常检测算法挑战赛」参赛代码。华中科技大学“计算机视觉”队取得复赛线上评测 **79.55 分、第 2 名**，获赛事**三等奖**。

每件产品对应五个固定机位。对训练中出现过的品类，程序用同类、同机位合格样品的局部特征检索缺陷。对新品类，程序将单图正常原型重建与同批其他产品的局部匹配结果融合。输出包含每件产品的异常分数和每个机位的灰度定位图。

| 路径 | 内容 |
| --- | --- |
| `run.py`、`inference_core.py` | 完整推理、按类别组织参考样品、生成产品分数与定位图 |
| `training/`、`config/` | 模型训练、正常样品划分、复赛样品清单及冻结参数 |
| `vendor/` | 比赛实际使用的模型与优化器代码，附上游许可 |
| `defense_prep/benchmark/` | 推理计时、资源统计、输出核验、对应测试与历史实测脚本 |
| `experiments/` | 开发阶段留存的正常检索对照实验脚本，保留原服务器路径与历史模块引用 |
| `method_explorer/dist/index.html` | 方法交互图解，可用浏览器打开 |
| `PROVENANCE.md` | 原始复现包的版本、参数与第三方来源记录 |

## 训练和推理

原训练使用 Linux、Python 3.10、NVIDIA RTX 4090 D、PyTorch 2.1.2 和 CUDA 11.8。仓库发布源码和配置。运行需要另行准备赛事图像和模型权重。训练 200 轮可以生成与推理入口兼容的模型。

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-training.txt
```

使数据根目录下的图像与 `config/` 中的相对路径一致，例如 `data/train_raw/Train/<category>/<sample>/0.png` 和 `data/test_b_raw/Test_B/<category>/<sample>/0.png`。每件产品有编号 0 至 4 的五幅视图。使用官方 DINOv2 ViT-B/14 reg4 骨干初始化训练。训练输出路径需为新的目录。[官方骨干权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth)

```bash
python training/train_a02_full.py --data-root /path/to/DATA_ROOT --backbone /path/to/dinov2_vitb14_reg4_pretrain.pth --output /path/to/new_training
python run.py --data-root /path/to/DATA_ROOT --checkpoint /path/to/new_training/model_epoch_200.pt --output /path/to/new_predictions
```

持有队伍原始权重时，可将 `--checkpoint` 指向该权重。持有原提交文件时，可用 `--reference /path/to/submission.zip` 核对输出。完整复赛清单含 100 类、2,250 件产品和 11,250 幅视图。保持同批产品的组成和机位顺序一致，才能重建新品类的互参考关系。

`vendor/` 内保留 INP-Former、DINOv2 等第三方实现的文件头和许可，具体来源见 `PROVENANCE.md`。
