# AGENTS.md — 自动化助手行为约束（本仓库）

本仓库属于 `nightglean` 组织，遵循组织级基准
[nightglean/.github/AGENTS.md](https://github.com/nightglean/.github/blob/main/AGENTS.md)。
本文件只列**本仓必须遵守的署名规则与底线约束**；与组织级不一致时，以更严格者为准。

> 本仓补充：Python 实验平台，结论必须能由代码复现；不得把单次运行的偶然结果写成结论。

---

## 一、署名（硬约束）

提交与 PR 的**唯一权威身份**，`author` 与 `committer` 都必须用它：

```text
Wang Sunyang <223229607+wang-sunyang@users.noreply.github.com>
```

### 禁止写成 author / committer

| 类别 | 禁止值 |
| --- | --- |
| 组织 / 厂牌名 | `nightglean`、`Nightglean Studio` |
| 模型名 | 任何 LLM、模型版本、AI 产品名 |
| 智能体工具名 | 任何 agent / coding assistant 的工具标识 |
| 集体名 | `XXX Contributors`、`XXX Team` 一类 |
| 化名 | 任何非本名的笔名或个人化名 |

### 禁止的 trailer

`Co-authored-by`、`Signed-off-by`、`Generated-by`、`Reviewed-by`、`Written-by`、`Assisted-by`

### 允许的披露方式

使用 AI 辅助实现是允许的，**如实写在 PR 正文**即可，不构成作者身份，也不得写进提交说明的 trailer 或代码注释。

---

## 二、历史身份怎么处理

本仓历史提交中存在非权威写法，已由 [`.mailmap`](.mailmap) 在**展示层**归并。

必须清楚：`.mailmap` **只影响显示**（`git log --use-mailmap`、`git shortlog`、GitHub 提交页作者名），
不改写提交对象里的真实姓名与邮箱，不产生新 SHA。它是事后补救，不是防线。

真正的防线是本文件第一节，以及每台机器上的：

```bash
git config --global user.name "Wang Sunyang"
git config --global user.email "223229607+wang-sunyang@users.noreply.github.com"
git config --global user.useConfigOnly true
```

---

## 三、不可违反的底线

- **门禁**：不得为了让改动通过而修改、删除、放宽门禁脚本或断言；不得 `--no-verify`、不得跳过失败用例、不得注释断言。
- **证据**：不得伪造构建截图、运行日志、测试覆盖率、性能数据。「CI 全绿」不等于「可发布」。
- **历史**：不得 force push、不得改写已推送历史、不得直推默认分支。删除已合并源分支前先打归档 tag。
- **提交内容**：不得提交凭据（token / 密钥 / 密码）、构建产物、个人可定位信息。
- **未运行的门禁**必须写「未运行 + 原因」，不得留空，不得写成通过。

---

## 四、必须停下来的情形

1. 需要修改或放宽门禁才能通过
2. 需要 force push 或改写历史
3. 需要删除 / 归档仓库、修改分支保护或权限
4. 需要提交凭据才能继续
5. 证据不足但任务要求给出确定性结论
6. 文档之间口径冲突，且判断不出哪一个是当前口径

停下来问维护者，不要自行决定。

---

## 五、本文件的修改

本文件可随本仓情况补充，但**不得放宽**第一节与第三节任何一条。
修改需走 PR，由维护者确认。
