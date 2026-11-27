# Claude Code への伝言：Muse の橋頭堡ブリッジを立ててください

## 目的
このPCに USB 接続された M5StickS3 を、クラウド側の Muse（以下「向こうの上司」）
が Tailscale 経由で直接いじれるようにする。そのための常駐プログラム
`bridge.py`（同フォルダ）を起動し、接続情報をユーザーに報告するのがゴール。
書き込みもシリアル読み取りも、最終的には向こうの上司がブリッジ経由で行う。

## ブリッジの仕様（bridge.py）
- シリアル(115200)を常時読んでバッファ保持： GET /serial?since=N
- ファーム書き込み： POST /flash（body = factoryイメージ全体、0x0 に書く）
- シリアル送信： POST /serial/send、リセット： POST /reset、状態： GET /status
- 全リクエストにヘッダ `X-Bridge-Token: <合言葉>` が必要

## 手順
1. Tailscale がこのPCに入っているか確認する。無ければインストールし、
   ユーザーの tailnet にログインする（ログイン承認はユーザーが行う）。
   このPCの Tailscale IP（100.x.x.x）を確認する。
2. 合言葉（トークン）を1つ決める。ランダムな文字列でよい。
   ユーザーにそのまま見せてよい（向こうの上司へ伝えるため）。
3. ブリッジを起動する（バックグラウンド常駐）：
   `python bridge.py --token <合言葉> --host <このPCのTailscale IP> --port 8765`
   - pyserial が無ければ自動で pip install される。
   - 起動したら `curl -H "X-Bridge-Token: <合言葉>" http://<Tailscale IP>:8765/status`
     で疎通確認し、`serial_connected: true` になることを見る。
     （StickS3 が通常起動中でもシリアルは掴める。掴めない場合は USB を挿し直す。）
4. 初回の実証として、同フォルダの `firmware.factory.bin` をブリッジ経由で
   書き込んでみる：
   `curl -X POST -H "X-Bridge-Token: <合言葉>" --data-binary @firmware.factory.bin http://<Tailscale IP>:8765/flash`
   成功したら StickS3 の画面と音をユーザーに確認してもらう
   （画面に `Zundamon` / `BtnA: speak`、起動時にクレジット告知＋
   「こんにちは、ずんだもんなのだ」が聞こえれば成功）。

## ユーザーへの報告フォーマット（この3点を必ず）
- このPCの Tailscale IP
- ブリッジのポート（8765）と合言葉（トークン）
- /status の serial_connected が true かどうか

この3点が向こうの上司に渡れば、向こうは tailnet 参加の承認リンクを出し、
承認後に直接ブリッジを叩いて開発を回し始める。

## 注意
- ブリッジは --host で Tailscale IP にだけ bind すること（LAN全体に開けない）。
- トークンが一致しないリクエストは 401 で弾く実装になっている。
- bridge.py は常駐させる。PCを再起動したら再び起動が必要
  （自動起動への登録は、ユーザーが望んだら行う）。
- ファームは実機未検証の初回版。音が出ない・画面に英語エラーが出る等は
  想定内なので、その文言をユーザーに報告してほしい（次の修正は向こうが行う）。
