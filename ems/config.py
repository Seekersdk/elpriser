from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    database_url: str | None = None
    postgres_host: str = "db"
    postgres_user: str = "ems"
    postgres_db: str = "ems"
    postgres_password: SecretStr = SecretStr("")
    dashboard_user: str = "ems"
    dashboard_password: SecretStr = SecretStr("")
    ems_api_token: SecretStr = SecretStr("")
    allow_unauthenticated: bool = False
    artifact_dir: Path = Path("/models")
    areas: str = "DK1,DK2,DE,NO2,SE3,SE4"
    eur_dkk: float = Field(7.46038, gt=0)
    bootstrap_days: int = Field(180, ge=30, le=1827)
    training_days: int = Field(730, ge=90, le=1827)
    model_threads: int = Field(2, ge=1, le=16)
    auto_train: bool = True
    restload_enabled: bool = True
    spike_feed_url: str = ""
    training_price_proxy: bool = True
    eds_url: str = "https://api.energidataservice.dk/dataset"
    eds_page_size: int = Field(10000, ge=100, le=100000)
    eds_pace_seconds: float = Field(2, ge=0)
    price_poll_minutes: int = Field(30, ge=15, le=360)
    weather_enabled: bool = True
    weather_latitude: float = Field(56.2, ge=-90, le=90)
    weather_longitude: float = Field(9.1, ge=-180, le=180)
    weather_de_north_latitude: float = Field(53.6, ge=-90, le=90)
    weather_de_north_longitude: float = Field(9.9, ge=-180, le=180)
    weather_de_ruhr_latitude: float = Field(51.45, ge=-90, le=90)
    weather_de_ruhr_longitude: float = Field(7.01, ge=-180, le=180)
    weather_archive_days: int = Field(120, ge=0, le=365)
    weather_model: str = "ecmwf_ifs"
    weather_url: str = "https://api.open-meteo.com/v1/forecast"
    weather_archive_url: str = "https://single-runs-api.open-meteo.com/v1/forecast"
    weather_observation_url: str = "https://archive-api.open-meteo.com/v1/archive"
    weather_api_key: SecretStr = SecretStr("")
    smard_enabled: bool = True
    entsoe_token: SecretStr = SecretStr("")
    gie_api_key: SecretStr = SecretStr("")
    licensed_market_csv: Path | None = None
    openai_api_key: SecretStr = SecretStr("")
    openai_event_model: str = "gpt-4.1-mini"
    openai_daily_model: str = "gpt-4.1-mini"
    event_budget_daily: int = Field(12, ge=0, le=100)
    extra_analysis: bool = True
    news_feeds: str = (
        "https://ec.europa.eu/commission/presscorner/api/rss?language=en,"
        "https://www.eia.gov/rss/press_rss.xml"
    )
    log_level: str = "INFO"

    @field_validator("licensed_market_csv", mode="before")
    @classmethod
    def empty_csv_path(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def validate_access(self):
        if not self.allow_unauthenticated:
            if len(self.dashboard_password.get_secret_value()) < 12:
                raise ValueError("Dashboard access requires a password of at least 12 characters")
            token = self.ems_api_token.get_secret_value()
            if token and len(token) < 24:
                raise ValueError("EMS token requires at least 24 characters")
        if not self.database_url and not self.postgres_password.get_secret_value():
            raise ValueError("Configure POSTGRES_PASSWORD or DATABASE_URL")
        return self

    @property
    def area_list(self):
        return list(dict.fromkeys(["DK1", *(x.strip() for x in self.areas.split(",") if x.strip())]))

    @property
    def db_url(self):
        return self.database_url or URL.create(
            "postgresql+psycopg", username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host, database=self.postgres_db,
        )


@lru_cache
def settings():
    return Settings()
