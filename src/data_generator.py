"""
Data Generator — Dataset Sintetis Ekspor Kopi Indonesia
=========================================================
Menghasilkan dataset realistis berdasarkan pola historis BPS/UN Comtrade.
Pola yang di-embed: seasonality, trend, COVID dip, variasi per negara.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _country_base_params():
    """
    Parameter dasar per negara — volume rata-rata bulanan (kg) & growth rate.
    Berdasarkan proporsi riil dari data UN Comtrade (approx).
    """
    return {
        # Top importers — high volume
        "United States":   {"base_volume": 8_500_000,  "growth": 0.025, "arabica_pref": 0.45},
        "Japan":           {"base_volume": 6_200_000,  "growth": 0.015, "arabica_pref": 0.35},
        "Germany":         {"base_volume": 5_800_000,  "growth": 0.020, "arabica_pref": 0.40},
        "Italy":           {"base_volume": 4_500_000,  "growth": 0.018, "arabica_pref": 0.50},
        "Malaysia":        {"base_volume": 4_200_000,  "growth": 0.030, "arabica_pref": 0.15},
        # Medium importers
        "Egypt":           {"base_volume": 3_800_000,  "growth": 0.022, "arabica_pref": 0.10},
        "United Kingdom":  {"base_volume": 3_200_000,  "growth": 0.025, "arabica_pref": 0.40},
        "Belgium":         {"base_volume": 2_800_000,  "growth": 0.015, "arabica_pref": 0.35},
        "India":           {"base_volume": 2_500_000,  "growth": 0.035, "arabica_pref": 0.20},
        "Philippines":     {"base_volume": 2_200_000,  "growth": 0.028, "arabica_pref": 0.15},
        # Lower-medium importers
        "South Korea":     {"base_volume": 1_800_000,  "growth": 0.040, "arabica_pref": 0.50},
        "Morocco":         {"base_volume": 1_500_000,  "growth": 0.010, "arabica_pref": 0.08},
        "Australia":       {"base_volume": 1_200_000,  "growth": 0.030, "arabica_pref": 0.55},
        "Russia":          {"base_volume": 1_800_000,  "growth": 0.020, "arabica_pref": 0.25},
        "Spain":           {"base_volume": 1_100_000,  "growth": 0.015, "arabica_pref": 0.35},
        # Smaller importers
        "Algeria":         {"base_volume": 900_000,    "growth": 0.012, "arabica_pref": 0.05},
        "Netherlands":     {"base_volume": 1_400_000,  "growth": 0.020, "arabica_pref": 0.40},
        "Thailand":        {"base_volume": 1_000_000,  "growth": 0.035, "arabica_pref": 0.10},
        "Singapore":       {"base_volume": 800_000,    "growth": 0.025, "arabica_pref": 0.30},
        "Canada":          {"base_volume": 700_000,    "growth": 0.028, "arabica_pref": 0.45},
    }


def _seasonal_factor(month: int) -> float:
    """
    Faktor musiman ekspor kopi Indonesia.
    Puncak: Mei–Agustus (musim panen utama Robusta Lampung/Jawa).
    Trough: Desember–Februari.
    """
    seasonal = {
        1: 0.80, 2: 0.75, 3: 0.85, 4: 0.95,
        5: 1.15, 6: 1.25, 7: 1.30, 8: 1.20,
        9: 1.05, 10: 0.95, 11: 0.85, 12: 0.78
    }
    return seasonal[month]


def _covid_factor(date: pd.Timestamp) -> float:
    """Faktor dampak COVID-19 terhadap ekspor."""
    if pd.Timestamp("2020-03-01") <= date <= pd.Timestamp("2020-06-30"):
        return 0.65  # Drop signifikan
    elif pd.Timestamp("2020-07-01") <= date <= pd.Timestamp("2020-12-31"):
        return 0.80  # Pemulihan bertahap
    elif pd.Timestamp("2021-01-01") <= date <= pd.Timestamp("2021-06-30"):
        return 0.90  # Hampir pulih
    return 1.0


def _generate_global_coffee_price(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """
    Harga kopi global ICO (USD/lb).
    Simulasi: ~1.0–2.5 USD/lb dengan trend naik dan volatilitas.
    """
    n = len(dates)
    base_price = 1.20
    trend = np.linspace(0, 0.8, n)  # Trend naik ~0.8 USD over 16 years
    
    # Seasonal component (kecil)
    months = np.array([d.month for d in dates])
    seasonal = 0.05 * np.sin(2 * np.pi * (months - 3) / 12)
    
    # Random walk component
    random_walk = np.cumsum(rng.normal(0, 0.02, n))
    random_walk = random_walk - np.linspace(random_walk[0], random_walk[-1], n)  # Detrend
    
    # Price spike 2021-2022 (frost di Brazil)
    spike = np.zeros(n)
    for i, d in enumerate(dates):
        if pd.Timestamp("2021-07-01") <= d <= pd.Timestamp("2022-06-30"):
            spike[i] = 0.5 * np.sin(np.pi * (d - pd.Timestamp("2021-07-01")).days / 365)
    
    price = base_price + trend + seasonal + random_walk * 0.3 + spike
    price = np.clip(price, 0.80, 3.00)
    return np.round(price, 4)


def _generate_usd_idr_rate(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """
    Kurs USD/IDR simulasi.
    Range: ~9,000 (2010) → ~15,500 (2025) dengan volatilitas.
    """
    n = len(dates)
    # Base trend: IDR depreciating over time
    base = np.linspace(9_000, 15_800, n)
    
    # Volatility events
    volatility = rng.normal(0, 200, n)
    
    # 2013 taper tantrum
    for i, d in enumerate(dates):
        if pd.Timestamp("2013-06-01") <= d <= pd.Timestamp("2013-12-31"):
            volatility[i] += 800
    
    # 2020 COVID shock
    for i, d in enumerate(dates):
        if pd.Timestamp("2020-03-01") <= d <= pd.Timestamp("2020-06-30"):
            volatility[i] += 1200
    
    rate = base + volatility
    rate = np.clip(rate, 8_500, 16_500)
    return np.round(rate, 0)


def generate_dataset() -> pd.DataFrame:
    """
    Generate dataset sintetis ekspor kopi Indonesia.
    
    Returns:
        pd.DataFrame: Dataset dengan kolom sesuai spesifikasi.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    
    dates = pd.date_range(start=config.START_DATE, end=config.END_DATE, freq="MS")
    n_dates = len(dates)
    
    # Generate global features (shared across all countries)
    global_coffee_price = _generate_global_coffee_price(dates, rng)
    usd_idr_rate = _generate_usd_idr_rate(dates, rng)
    
    country_params = _country_base_params()
    start_year = dates.min().year
    records = []
    
    for country in config.COUNTRIES:
        params = country_params[country]
        base_vol_ton = params["base_volume"] / 1000.0  # Konversi kg → ton
        growth = params["growth"]
        arabica_pref = params["arabica_pref"]
        
        for coffee_type in config.COFFEE_TYPES:
            # Tentukan proporsi tipe kopi
            if coffee_type == "Arabica":
                type_ratio = arabica_pref
            else:
                type_ratio = 1.0 - arabica_pref
            
            for i, date in enumerate(dates):
                year_idx = date.year - start_year
                month = date.month
                
                # Base volume (ton) dengan growth
                trend_factor = (1 + growth) ** year_idx
                vol_ton = base_vol_ton * type_ratio * trend_factor
                
                # Seasonal
                vol_ton *= _seasonal_factor(month)
                
                # COVID impact
                vol_ton *= _covid_factor(date)
                
                # Country-specific noise
                noise = rng.normal(1.0, 0.08)
                vol_ton *= noise
                
                # Korelasi dengan harga global (inverse — harga naik, volume sedikit turun)
                price_effect = 1.0 - 0.05 * (global_coffee_price[i] - 1.5)
                vol_ton *= price_effect
                
                vol_ton = max(vol_ton, 0)
                
                # Harga per kg (bervariasi per tipe & tujuan)
                if coffee_type == "Arabica":
                    price_base = 4.5 + rng.normal(0, 0.3)
                else:
                    price_base = 2.8 + rng.normal(0, 0.2)
                
                # Harga naik seiring waktu
                price_per_kg = price_base * (1 + 0.02 * year_idx) + rng.normal(0, 0.1)
                price_per_kg = max(price_per_kg, 1.0)
                
                # Nilai FOB USD = volume (ton) * 1000 * harga/kg
                value_usd = vol_ton * 1000.0 * price_per_kg
                production = round(680_000 + 10_000 * year_idx + rng.normal(0, 15_000), 0)
                
                records.append({
                    "date": date,
                    "country": country,
                    "coffee_type": coffee_type,
                    "volume_ton": round(vol_ton, 2),
                    "value_usd": round(value_usd, 2),
                    "price_per_kg": round(price_per_kg, 4),
                    "global_coffee_price": global_coffee_price[i],
                    "usd_idr_rate": usd_idr_rate[i],
                    "production": production,
                    "month": month,
                    "quarter": (month - 1) // 3 + 1,
                    "year": date.year,
                })
    
    df = pd.DataFrame(records)
    df = df.sort_values(["date", "country", "coffee_type"]).reset_index(drop=True)
    
    return df


def save_raw_data(df: pd.DataFrame) -> Path:
    """Simpan dataset mentah ke CSV."""
    output_path = config.RAW_DATA_FILE
    df.to_csv(output_path, index=False)
    print(f"✅ Dataset sintetis disimpan: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Periode: {df['date'].min()} — {df['date'].max()}")
    print(f"   Negara: {df['country'].nunique()}")
    print(f"   Total records: {len(df):,}")
    return output_path


if __name__ == "__main__":
    print("🔄 Generating dataset sintetis ekspor kopi Indonesia...")
    df = generate_dataset()
    save_raw_data(df)
    
    # Quick stats
    print("\n📊 Statistik Ringkas:")
    print(f"   Volume total: {df['volume_ton'].sum():,.2f} ton")
    print(f"   Nilai total: ${df['value_usd'].sum():,.0f}")
    print(f"   Rata-rata harga/kg: ${df['price_per_kg'].mean():.2f}")
    print(f"\n   Top 5 negara (volume):")
    top = df.groupby("country")["volume_ton"].sum().sort_values(ascending=False).head()
    for country, vol in top.items():
        print(f"   - {country}: {vol:,.2f} ton")
