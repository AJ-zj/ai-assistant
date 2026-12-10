"""Return the server's local time, weekday, and UTC offset."""

from datetime import datetime


class Get_time:
    def run(self, text: str = "") -> str:
        now = datetime.now().astimezone()
        weekday = "一二三四五六日"[now.weekday()]
        offset = now.strftime("%z")
        return f"{now:%Y-%m-%d %H:%M:%S} 星期{weekday} UTC{offset[:3]}:{offset[3:]}"


get_time = Get_time()
