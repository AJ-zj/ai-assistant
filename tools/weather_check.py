"""Current weather with credential-free Open-Meteo fallback."""

import httpx

from config.setting import TIME_OUT, get_env


def _get_json(url: str, params: dict) -> dict:
    response = httpx.get(url, params=params, timeout=min(TIME_OUT, 10))
    response.raise_for_status()
    return response.json()


_WEATHER = {
    0: "晴", 1: "晴间多云", 2: "少云", 3: "阴", 45: "雾", 48: "冻雾",
    51: "小毛毛雨", 53: "毛毛雨", 55: "较强毛毛雨", 56: "轻微冻毛毛雨", 57: "冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "小冻雨", 67: "较强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨", 85: "阵雪", 86: "强阵雪",
    95: "雷雨", 96: "雷雨伴小冰雹", 99: "雷雨伴大冰雹",
}


class WeatherCheck:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key

    def lookup(self, city: str) -> str:
        city = city.partition("\n")[0].strip()
        if not city:
            raise ValueError("请输入城市名")
        api_key = get_env("SENIVERSE_API_KEY") or self.api_key
        if api_key:
            try:
                data = _get_json(
                    "https://api.seniverse.com/v3/weather/now.json",
                    {"key": api_key, "location": city, "language": "zh-Hans", "unit": "c"},
                )
                result = data["results"][0]["now"]
                return f"当前{city}天气：{result['text']}，温度：{result['temperature']}℃（心知天气）"
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                pass

        try:
            locations = _get_json(
                "https://geocoding-api.open-meteo.com/v1/search",
                {"name": city, "count": 1, "language": "zh", "format": "json"},
            ).get("results")
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            raise ValueError(f"暂时无法查询「{city}」的位置，请稍后重试") from None
        if not locations:
            raise ValueError(f"未找到城市「{city}」，请补充地区或尝试英文城市名")
        try:
            place = locations[0]
            current = _get_json(
                "https://api.open-meteo.com/v1/forecast",
                {
                    "latitude": place["latitude"], "longitude": place["longitude"],
                    "current": "temperature_2m,weather_code", "timezone": "auto",
                },
            )["current"]
            weather = _WEATHER.get(current["weather_code"], "天气状况未知")
            location = place.get("name") or city
            return f"当前{location}天气：{weather}，温度：{current['temperature_2m']}℃（Open-Meteo）"
        except (httpx.HTTPError, ValueError, AttributeError, KeyError, IndexError, TypeError):
            raise ValueError(f"暂时无法获取「{city}」的天气，请稍后重试") from None

    def run(self, city: str) -> str:
        try:
            return self.lookup(city)
        except ValueError as exc:
            return str(exc)


weather_check = WeatherCheck()
