# 管理员上传

文档上传使用服务器端 `ADMIN_TOKEN` 鉴权。未配置或不足 32 字节时关闭管理员访问（503）；未携带有效 `Authorization: Bearer …` 的请求返回 401，并在读取上传正文之前拒绝。知识库浏览和问答继续开放。

在服务器 `/opt/sanguo/.env` 中设置至少 32 字节的随机密钥：

```sh
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
```

将生成值作为 `ADMIN_TOKEN` 保存到 `.env`，不要写入源码、`VITE_` 变量、URL 或前端产物。更改后运行 `sudo systemctl restart sanguo` 生效。

通过 HTTPS 打开知识库，输入密钥并点击“验证管理员”后上传。凭证只留在当前页面内存中，刷新、离开页面或点击“退出管理员”后清除。

现有公网地址使用 HTTP，页面会关闭管理员密钥输入以避免明文传输。未配置 HTTPS 时，可从自己的电脑建立 SSH 隧道，再通过 `http://127.0.0.1:18080/#library` 管理：

```sh
ssh -N -L 18080:127.0.0.1:8080 ubuntu@111.230.129.192
```

通过受信任连接调用 `GET /api/admin/session` 可验证密钥；上传仍使用 `POST /api/library/upload`，在请求头传入同一 Bearer 密钥。公网 HTTP 上不要发送管理员凭证。普通访客无权变更知识库。

回归检查（不调用模型服务，授权上传测试只使用临时目录）：

```sh
python -m unittest discover -s backend/tests -v
npm run build
```
