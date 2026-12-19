# 工具使用问题记录 2026-11-27

## run_code / REPL 变量冲突
- 现象：`Identifier 'X' has already been declared`
- 根因：run_code 顶层 const/let 跨调用持久，重复声明即报错
- 规避：每次调用用全新变量名（如 fv2W、xcomp、slr 递增），或对已有变量赋值

## run_code 中文字符串 / 多行参数
- 现象：`Unexpected token string literal`
- 根因：JS 模板字符串里嵌中文、反斜杠、$、多行时解析失败；description 偶发丢失
- 规避：写 Python 脚本文件（ASCII 内容 + unicode 转义）再 ops_bash 执行；或改用 tools.edit

## Python 脚本中文编码
- 现象：`SyntaxError: unterminated string literal`，日志里中文变乱码
- 根因：write 脚本含中文时 Windows 控制台按 GBK 解码
- 规避：脚本内容全 ASCII，中文用 \uXXXX 转义；或直接 tools.edit 写文档

## ops_bash 前台超时
- 现象：120s 默认超时，benchmark 12/20 步常超
- 规避：run_in_background=true 拿 job_id，job_output 轮询；长 A/B 分开跑

## job_output 输出丢失
- 现象：completed 后 text 为空
- 规避：命令输出重定向到 _archive/*.log，再 grep 文件，不依赖 job text

## 环境内存波动
- 现象：bench_ready 内存 5.8~6.1GB 时墙钟 med 从 3.6s 恶化到 7~12s，不可信
- 规避：内存 >=8GB 才用墙钟；否则用 rvc_ts_stats 硬件计数器（busy/submits，不受内存影响）

## 慢探针
- count_src.py 用 traceback.extract_stack 每步抓栈，6 步跑 >10 分钟
- 规避：limit=3 的轻量版 lite_src.py；或 grep 代码定位

## 残留锁
- 现象：train_lock PID 残留导致 bench_ready FAIL
- 规避：kill job 后删除 workspaces/.train_lock

## 未解决
- ask_user_question 需 timeoutMs=600000，默认 120000 会 ASK_ABORTED
