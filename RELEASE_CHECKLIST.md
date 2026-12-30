# GitHub 发布检查清单

目标仓库：`https://github.com/gzchengzhi/miniature-llm`  
默认分支：`main`  
首个建议标签：`v0.1.0`

## 已完成

- [x] 六种反应各 20 个普通语调框架，共 120 个。
- [x] 喜欢与厌恶各 20 个偏好框架。
- [x] 偏好问题独立于事实问答，同一会话内立场一致。
- [x] 默认路径不加载 PyTorch；小模型仅由 `--use-model` 启用。
- [x] 全量 80 项自动化测试通过。
- [x] 关联权重分档只影响表达，不改变未知、显式否定或规则真值。
- [x] 可选模型错误候选能够被校验器拒绝并回退。
- [x] `requirements.txt` 文件名与 README 安装命令一致。
- [x] 已添加 MIT `LICENSE`。
- [x] 已准备 `GITHUB_RELEASE.md` 和 `CHANGELOG.md`。
- [x] 完整 ZIP 包含可选检查点，源码仓库继续忽略 `checkpoints/`。

## 发布前由维护者确认

- [ ] 核对 `LICENSE` 中的版权持有人表述是否符合个人发布习惯。
- [ ] 检查 `git status`，确认没有本地配置、凭据、缓存或无关文件进入提交。
- [ ] 阅读 `GITHUB_RELEASE.md`，确认公开说明中的功能边界和评估数字。
- [ ] 在本地或 CI 再运行一次全量测试。
- [ ] 确认完整 ZIP 的资产名称和大小，并保留其校验值。

## 建议命令

以下命令供维护者审核后执行，不属于已经完成的远程操作：

```bash
git status
python -m unittest discover -s tests -v

git add .
git commit -m "Prepare v0.1.0 release"
git push origin main

git tag -a v0.1.0 -m "Concept network and optional emotional intonation bank"
git push origin v0.1.0
```

如果远端 `main` 已有本地没有的新提交，先正常拉取、检查并整合变更，再提交和打标签；不要强制推送。

## 在 GitHub 页面创建 Release

1. 打开仓库的 **Releases**，选择 **Draft a new release**。
2. 选择已推送的 `v0.1.0`，目标分支为 `main`。
3. 标题填写：`v0.1.0：概念网络、扩展动物领域与可选情绪语调库`。
4. 将 `GITHUB_RELEASE.md` 中“Release 正文”部分复制到描述区域。
5. 上传 `小动物领域模型-v0.1.0-GitHub发布版.zip` 作为完整资产。
6. 保留 GitHub 自动生成的 Source code 资产；它们不包含被忽略的模型检查点。
7. 作为首个带标签版本，可勾选 **Set as the latest release**。
8. 发布后重新下载完整资产，做一次解压、测试和默认对话冒烟检查。

## 发布后验收

```bash
python -m unittest discover -s tests -v
python -S emotion_verbalizer.py --prompt "你喜欢虫子吗？" --seed 5
python emotion_verbalizer.py --prompt "老虎吃什么？" --seed 7
```

第三条在源码克隆中不需要模型检查点。只有使用 `--use-model` 时，才需要完整资产中的检查点或重新训练。
