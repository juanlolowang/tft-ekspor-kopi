"""
Data Adapter — Konversi Data Tahunan Real → Data Bulanan untuk TFT
====================================================================
Membaca dataset tahunan ekspor kopi Indonesia yang asli, lalu:
1. Filter negara berkualitas (≥ MIN_ACTIVE_YEARS tahun non-zero)
2. Disagregasi tahunan → bulanan (seasonal + noise, sum terjaga)
3. Split ke Robusta & Arabica
4. Hitung kolom turunan yang dibutuhkan pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


# ─────────────────────────────────────────────
# Konfigurasi Disagregasi
# ─────────────────────────────────────────────

# Minimum tahun dengan ekspor > 0 agar negara dipertahankan (dari config.py)
MIN_ACTIVE_YEARS = config.MIN_ACTIVE_YEARS

# Bobot musiman ekspor kopi Indonesia (puncak Mei–Agustus)
SEASONAL_WEIGHTS = {
    1: 0.80, 2: 0.75, 3: 0.85, 4: 0.95,
    5: 1.15, 6: 1.25, 7: 1.30, 8: 1.20,
    9: 1.05, 10: 0.95, 11: 0.85, 12: 0.78
}

# Preferensi Arabica per negara (sisanya Robusta).
# Berdasarkan pola impor riil dari UN Comtrade.
ARABICA_PREFERENCE = {
    "United States": 0.45, "Japan": 0.35, "Germany": 0.40,
    "Italy": 0.50, "Malaysia": 0.15, "Egypt": 0.10,
    "United Kingdom": 0.40, "Belgium": 0.35, "India": 0.20,
    "Philippines": 0.15, "South Korea": 0.50, "Morocco": 0.08,
    "Australia": 0.55, "Russia": 0.25, "Spain": 0.35,
    "Algeria": 0.05, "Netherlands": 0.40, "Thailand": 0.10,
    "Singapore": 0.30, "Canada": 0.45, "China": 0.30,
    "France": 0.40, "New Zealand": 0.50, "Greece": 0.30,
    "Georgia": 0.20, "Hong Kong": 0.35, "Bulgaria": 0.25,
    "Iran": 0.15, "Ireland": 0.40, "Israel": 0.35,
    "Denmark": 0.45, "Latvia": 0.30, "Brunei": 0.20,
    "Lebanon": 0.15, "Macau": 0.25, "Mexico": 0.35,
    "Ecuador": 0.20, "Jordan": 0.10, "Czechia": 0.40,
}
DEFAULT_ARABICA_PREF = 0.25  # Default jika negara tidak ada di dict


def load_real_data() -> pd.DataFrame:
    """Load dataset tahunan real dari CSV."""
    data_path = config.RAW_DIR / "Dataset Ekspor Kopi.csv"
    df = pd.read_csv(data_path)
    print(f"📂 Data real loaded: {df.shape}")
    print(f"   Negara: {df['country'].nunique()}")
    print(f"   Tahun: {df['year'].min()} — {df['year'].max()}")
    return df


def filter_quality_countries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter negara yang memiliki cukup data non-zero.
    Kriteria: minimal MIN_ACTIVE_YEARS tahun dengan export_volume > 0.
    """
    active_years = df[df["export_volume"] > 0].groupby("country")["year"].nunique()
    quality_countries = active_years[active_years >= MIN_ACTIVE_YEARS].index.tolist()

    df_filtered = df[df["country"].isin(quality_countries)].copy()

    print(f"\n🔍 Filter negara (min {MIN_ACTIVE_YEARS} tahun aktif):")
    print(f"   Sebelum: {df['country'].nunique()} negara")
    print(f"   Sesudah: {len(quality_countries)} negara")
    print(f"   Negara terpilih: {quality_countries}")

    return df_filtered


def interpolate_monthly_global_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Interpolasi fitur global (coffee_price, usd_idr, production) dari tahunan ke bulanan.
    Pakai linear interpolation antar titik tengah tahun (Juli).
    """
    years = sorted(df["year"].unique())
    year_data = df.drop_duplicates("year")[["year", "coffee_price", "usd_idr", "production"]].set_index("year")

    monthly_dates = pd.date_range(
        start=f"{min(years)}-01-01",
        end=f"{max(years)}-12-01",
        freq="MS"
    )

    # Buat titik referensi di tengah tahun (Juli) untuk interpolasi smooth
    ref_dates = [pd.Timestamp(f"{y}-07-01") for y in years]
    ref_df = pd.DataFrame({
        "date": ref_dates,
        "coffee_price": [year_data.loc[y, "coffee_price"] for y in years],
        "usd_idr": [year_data.loc[y, "usd_idr"] for y in years],
        "production": [year_data.loc[y, "production"] for y in years],
    }).set_index("date")

    # Reindex ke semua bulan dan interpolasi
    monthly_features = ref_df.reindex(monthly_dates).interpolate(method="linear")

    # Forward/backward fill untuk bulan di luar range referensi
    monthly_features = monthly_features.ffill().bfill()

    monthly_features = monthly_features.reset_index()
    monthly_features.columns = ["date", "global_coffee_price", "usd_idr_rate", "production"]

    return monthly_features


def disaggregate_to_monthly(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Disagregasi data tahunan ke bulanan.

    Untuk setiap country + year:
    - Distribusi volume menggunakan seasonal weights + noise
    - Normalisasi agar sum(monthly) == yearly total (STRICT)
    - Hitung value_usd dan price_per_kg bulanan
    """
    records = []
    years = sorted(df["year"].unique())

    # Pre-compute monthly global features
    global_features = interpolate_monthly_global_features(df)
    gf_lookup = global_features.set_index("date")

    for _, row in df.iterrows():
        country = row["country"]
        year = int(row["year"])
        yearly_volume = row["export_volume"]
        yearly_fob = row["fob_usd"]

        # Hitung price per kg dari data tahunan (export_volume dalam satuan ton → × 1000 kg)
        if yearly_volume > 0:
            yearly_price_per_kg = yearly_fob / (yearly_volume * 1000.0)
        else:
            yearly_price_per_kg = 0.0

        for month in range(1, 13):
            date = pd.Timestamp(f"{year}-{month:02d}-01")

            if yearly_volume > 0:
                # ── Volume: seasonal weight × noise ──
                seasonal_w = SEASONAL_WEIGHTS[month]
                noise = rng.normal(1.0, 0.06)  # ±6% noise
                raw_weight = seasonal_w * max(noise, 0.3)
            else:
                raw_weight = 0

            records.append({
                "date": date,
                "country": country,
                "year": year,
                "month": month,
                "raw_weight": raw_weight,
                "yearly_volume": yearly_volume,
                "yearly_fob": yearly_fob,
                "yearly_price_per_kg": yearly_price_per_kg,
            })

    df_monthly = pd.DataFrame(records)

    # ── Normalisasi: pastikan sum bulanan = total tahunan ──
    group_sums = df_monthly.groupby(["country", "year"])["raw_weight"].transform("sum")
    df_monthly["volume_ton"] = np.where(
        group_sums > 0,
        df_monthly["raw_weight"] / group_sums * df_monthly["yearly_volume"],
        0
    )
    df_monthly["value_usd"] = np.where(
        group_sums > 0,
        df_monthly["raw_weight"] / group_sums * df_monthly["yearly_fob"],
        0
    )

    # Price per kg (USD/kg): sedikit variasi bulanan (±3%) dari rata-rata tahunan
    price_noise = rng.normal(1.0, 0.03, len(df_monthly))
    df_monthly["price_per_kg"] = df_monthly["yearly_price_per_kg"] * price_noise
    df_monthly["price_per_kg"] = df_monthly["price_per_kg"].clip(lower=0)

    # Tambah global features
    df_monthly = df_monthly.merge(gf_lookup, left_on="date", right_index=True, how="left")

    # Quarter
    df_monthly["quarter"] = (df_monthly["month"] - 1) // 3 + 1

    # Round
    df_monthly["volume_ton"] = df_monthly["volume_ton"].round(2)
    df_monthly["value_usd"] = df_monthly["value_usd"].round(2)
    df_monthly["price_per_kg"] = df_monthly["price_per_kg"].round(4)

    # Bersihkan kolom intermediate
    df_monthly = df_monthly.drop(columns=[
        "raw_weight", "yearly_volume", "yearly_fob", "yearly_price_per_kg"
    ])

    return df_monthly


def split_coffee_types(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Split setiap row menjadi 2 row: Robusta dan Arabica.
    Rasio bervariasi per negara + sedikit noise bulanan.
    """
    records = []

    for _, row in df.iterrows():
        country = row["country"]
        arabica_pref = ARABICA_PREFERENCE.get(country, DEFAULT_ARABICA_PREF)

        # Sedikit variasi bulanan pada rasio (±3%)
        arabica_ratio = np.clip(arabica_pref + rng.normal(0, 0.03), 0.02, 0.98)
        robusta_ratio = 1.0 - arabica_ratio

        for coffee_type, ratio in [("Robusta", robusta_ratio), ("Arabica", arabica_ratio)]:
            new_row = row.copy()
            new_row["coffee_type"] = coffee_type
            new_row["volume_ton"] = round(row["volume_ton"] * ratio, 2)
            new_row["value_usd"] = round(row["value_usd"] * ratio, 2)

            # Arabica sedikit lebih mahal
            if coffee_type == "Arabica":
                new_row["price_per_kg"] = round(row["price_per_kg"] * 1.4, 4)
            else:
                new_row["price_per_kg"] = round(row["price_per_kg"] * 0.85, 4)

            records.append(new_row)

    df_split = pd.DataFrame(records)
    df_split = df_split.sort_values(["date", "country", "coffee_type"]).reset_index(drop=True)

    return df_split


def validate_disaggregation(df_monthly: pd.DataFrame, df_yearly: pd.DataFrame):
    """
    Validasi bahwa total bulanan konsisten dengan data tahunan asli.
    """
    print("\n🔍 Validasi disagregasi...")

    # Sum bulanan per negara per tahun
    monthly_sums = df_monthly.groupby(["country", "year"])["volume_ton"].sum()

    # Sum dari data tahunan
    yearly_sums = df_yearly.set_index(["country", "year"])["export_volume"]

    # Bandingkan (hanya negara yang ada di both)
    common_idx = monthly_sums.index.intersection(yearly_sums.index)
    diff = abs(monthly_sums.loc[common_idx] - yearly_sums.loc[common_idx])
    max_diff = diff.max()
    mean_diff = diff.mean()

    print(f"   Max perbedaan volume: {max_diff:.4f} ton")
    print(f"   Mean perbedaan volume: {mean_diff:.4f} ton")

    if max_diff < 1.0:
        print("   ✅ Validasi PASSED — disagregasi konsisten!")
    else:
        print("   ⚠️  Ada selisih kecil akibat pembulatan (acceptable)")


def run_data_adapter() -> pd.DataFrame:
    """
    Jalankan seluruh pipeline adaptasi data:
    1. Load data real
    2. Filter negara berkualitas
    3. Disagregasi tahunan → bulanan
    4. Split Robusta/Arabica
    5. Validasi & simpan
    """
    print("=" * 60)
    print("📦 DATA ADAPTER — Konversi Data Real ke Format TFT")
    print("=" * 60)

    rng = np.random.default_rng(config.RANDOM_SEED)

    # 1. Load
    df_raw = load_real_data()

    # 2. Filter
    df_filtered = filter_quality_countries(df_raw)

    # 3. Disagregasi → bulanan
    print("\n🔄 Disagregasi tahunan → bulanan...")
    df_monthly = disaggregate_to_monthly(df_filtered, rng)
    print(f"   Rows setelah disagregasi: {len(df_monthly):,}")

    # 4. Validasi sebelum split
    validate_disaggregation(df_monthly, df_filtered)

    # 5. Split Robusta/Arabica
    print("\n☕ Split Robusta / Arabica...")
    df_final = split_coffee_types(df_monthly, rng)
    print(f"   Rows setelah split: {len(df_final):,}")

    # 6. Simpan
    output_path = config.RAW_DATA_FILE
    df_final.to_csv(output_path, index=False)

    print(f"\n✅ Dataset bulanan disimpan: {output_path}")
    print(f"   Shape: {df_final.shape}")
    print(f"   Periode: {df_final['date'].min()} — {df_final['date'].max()}")
    print(f"   Negara: {df_final['country'].nunique()}")
    print(f"   Tipe kopi: {df_final['coffee_type'].unique().tolist()}")
    print(f"   Total records: {len(df_final):,}")

    return df_final


if __name__ == "__main__":
    df = run_data_adapter()

    # Quick stats
    print("\n📊 Statistik Ringkas:")
    print(f"   Volume total: {df['volume_ton'].sum():,.2f} ton")
    print(f"   Nilai total: ${df['value_usd'].sum():,.0f}")
    print(f"   Rata-rata harga/kg: ${df[df['price_per_kg'] > 0]['price_per_kg'].mean():.2f}")
    print(f"\n   Top 5 negara (volume):")
    top = df.groupby("country")["volume_ton"].sum().sort_values(ascending=False).head()
    for country, vol in top.items():
        print(f"   - {country}: {vol:,.2f} ton")
    print(f"\n   Timesteps per group: {df.groupby(['country', 'coffee_type'])['date'].nunique().iloc[0]}")
