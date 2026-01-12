"""
Complete Automated Table Analysis Tool
A single-file, end-to-end working Python tool for data analysis.

Usage:
    python table_analyzer.py                    # Run with sample data
    python table_analyzer.py your_data.csv      # Analyze CSV file
    python table_analyzer.py your_data.xlsx     # Analyze Excel file

Output:
    - Console report with insights
    - HTML visualizations saved to 'output/' folder
    - JSON report saved to 'output/analysis_report.json'
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from typing import Dict, Any, List, Union, Optional, Tuple
from dataclasses import dataclass, asdict
from scipy import stats
from itertools import combinations
import json
import time
import sys
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class ColumnSchema:
    """Schema information for a single column."""
    name: str
    inferred_type: str
    native_dtype: str
    unique_count: int
    missing_percentage: float
    cardinality: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# DATA LOADER
# ============================================================================

class DataLoader:
    """Handles loading data from various sources."""
    
    @staticmethod
    def load(input_data: Union[pd.DataFrame, str, Path], 
             sample_size: Optional[int] = None,
             max_rows: int = 5_000_000) -> pd.DataFrame:
        """Load data from DataFrame, CSV, or Excel."""
        if isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        elif isinstance(input_data, (str, Path)):
            file_path = Path(input_data)
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            suffix = file_path.suffix.lower()
            if suffix == '.csv':
                try:
                    df = pd.read_csv(file_path)
                except UnicodeDecodeError:
                    df = pd.read_csv(file_path, encoding='latin1')
            elif suffix in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file format: {suffix}")
        else:
            raise TypeError(f"Unsupported input type: {type(input_data)}")
        
        if df.empty:
            raise ValueError("Dataset is empty")
        
        if len(df) > max_rows:
            sample_size = min(max_rows, len(df))
            df = df.sample(n=sample_size, random_state=42)
            
        if sample_size and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42)
            
        return df


# ============================================================================
# SCHEMA INFERRER
# ============================================================================

class SchemaInferrer:
    """Infers schema and metadata from datasets."""
    
    BOOLEAN_VALUES = {'0', '1', 'true', 'false', 'yes', 'no', 't', 'f', 'y', 'n', 
                      0, 1, True, False}
    
    @staticmethod
    def infer_schema(df: pd.DataFrame) -> Dict[str, ColumnSchema]:
        """Infer schema for all columns."""
        schema = {}
        for col in df.columns:
            schema[col] = SchemaInferrer._infer_column_schema(df, col)
        return schema
    
    @staticmethod
    def _infer_column_schema(df: pd.DataFrame, col: str) -> ColumnSchema:
        """Infer schema for a single column."""
        series = df[col]
        unique_count = series.nunique()
        missing_pct = (series.isna().sum() / len(series)) * 100
        native_dtype = str(series.dtype)
        inferred_type = SchemaInferrer._infer_type(series, unique_count)
        cardinality = SchemaInferrer._classify_cardinality(unique_count)
        
        return ColumnSchema(
            name=col,
            inferred_type=inferred_type,
            native_dtype=native_dtype,
            unique_count=unique_count,
            missing_percentage=round(missing_pct, 2),
            cardinality=cardinality
        )
    
    @staticmethod
    def _infer_type(series: pd.Series, unique_count: int) -> str:
        """Infer the semantic type of a column."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return "text"
        
        if SchemaInferrer._is_boolean(non_null):
            return "boolean"
        
        if SchemaInferrer._is_datetime(series):
            return "datetime"
        
        if pd.api.types.is_numeric_dtype(series):
            if unique_count < 20:
                return "categorical"
            return "numeric"
        
        if unique_count < 100 or (unique_count / len(series) < 0.5):
            return "categorical"
        
        return "text"
    
    @staticmethod
    def _is_boolean(series: pd.Series) -> bool:
        """Check if series contains boolean values."""
        unique_vals = set(series.unique())
        normalized = set()
        for val in unique_vals:
            if isinstance(val, str):
                normalized.add(val.lower())
            else:
                normalized.add(val)
        return normalized.issubset(SchemaInferrer.BOOLEAN_VALUES)
    
    @staticmethod
    def _is_datetime(series: pd.Series) -> bool:
        """Check if series contains datetime values."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if series.dtype == 'object':
            sample = series.dropna().head(100)
            try:
                pd.to_datetime(sample, errors='raise')
                return True
            except (ValueError, TypeError):
                return False
        return False
    
    @staticmethod
    def _classify_cardinality(unique_count: int) -> str:
        """Classify cardinality."""
        if unique_count < 20:
            return "low"
        elif unique_count <= 100:
            return "medium"
        else:
            return "high"
    
    @staticmethod
    def convert_types(df: pd.DataFrame, schema: Dict[str, ColumnSchema]) -> pd.DataFrame:
        """Convert columns to inferred types."""
        df = df.copy()
        for col, col_schema in schema.items():
            if col_schema.inferred_type == "datetime":
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                except Exception:
                    pass
        return df


# ============================================================================
# DATA PROFILER
# ============================================================================

class DataProfiler:
    """Computes comprehensive statistics for datasets."""
    
    @staticmethod
    def profile(df: pd.DataFrame, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Generate complete data profile."""
        profile = {}
        for col, col_schema in schema.items():
            col_type = col_schema.inferred_type
            
            if col_type == "numeric":
                profile[col] = DataProfiler._profile_numeric(df[col])
            elif col_type == "categorical":
                profile[col] = DataProfiler._profile_categorical(df[col])
            elif col_type == "datetime":
                profile[col] = DataProfiler._profile_datetime(df[col])
            elif col_type == "boolean":
                profile[col] = DataProfiler._profile_boolean(df[col])
            else:
                profile[col] = DataProfiler._profile_text(df[col])
        
        return profile
    
    @staticmethod
    def _profile_numeric(series: pd.Series) -> Dict[str, Any]:
        """Profile numeric column."""
        clean = series.dropna()
        if len(clean) == 0:
            return {"error": "All values are missing"}
        
        q1 = clean.quantile(0.25)
        q3 = clean.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = clean[(clean < lower_bound) | (clean > upper_bound)]
        
        return {
            "mean": float(clean.mean()),
            "median": float(clean.median()),
            "std": float(clean.std()),
            "min": float(clean.min()),
            "max": float(clean.max()),
            "q1": float(q1),
            "q3": float(q3),
            "skewness": float(stats.skew(clean)),
            "kurtosis": float(stats.kurtosis(clean)),
            "outlier_count": len(outliers),
            "outlier_percentage": round((len(outliers) / len(clean)) * 100, 2)
        }
    
    @staticmethod
    def _profile_categorical(series: pd.Series, top_n: int = 5) -> Dict[str, Any]:
        """Profile categorical column."""
        clean = series.dropna()
        if len(clean) == 0:
            return {"error": "All values are missing"}
        
        value_counts = clean.value_counts()
        mode = value_counts.index[0] if len(value_counts) > 0 else None
        probabilities = value_counts / len(clean)
        entropy = -sum(probabilities * np.log2(probabilities + 1e-10))
        
        return {
            "mode": str(mode),
            "mode_frequency": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            "mode_percentage": round((value_counts.iloc[0] / len(clean)) * 100, 2) if len(value_counts) > 0 else 0,
            "top_categories": {str(k): int(v) for k, v in value_counts.head(top_n).items()},
            "entropy": float(entropy),
            "unique_count": len(value_counts)
        }
    
    @staticmethod
    def _profile_datetime(series: pd.Series) -> Dict[str, Any]:
        """Profile datetime column."""
        clean = pd.to_datetime(series, errors='coerce').dropna()
        if len(clean) == 0:
            return {"error": "All values are missing or invalid"}
        
        min_date = clean.min()
        max_date = clean.max()
        time_span = (max_date - min_date).days
        
        return {
            "min_date": str(min_date),
            "max_date": str(max_date),
            "time_span_days": int(time_span)
        }
    
    @staticmethod
    def _profile_boolean(series: pd.Series) -> Dict[str, Any]:
        """Profile boolean column."""
        clean = series.dropna()
        if len(clean) == 0:
            return {"error": "All values are missing"}
        
        value_counts = clean.value_counts()
        return {
            "true_count": int(value_counts.get(True, 0)),
            "false_count": int(value_counts.get(False, 0)),
            "true_percentage": round((value_counts.get(True, 0) / len(clean)) * 100, 2)
        }
    
    @staticmethod
    def _profile_text(series: pd.Series) -> Dict[str, Any]:
        """Profile text column."""
        clean = series.dropna()
        if len(clean) == 0:
            return {"error": "All values are missing"}
        
        lengths = clean.astype(str).str.len()
        return {
            "avg_length": float(lengths.mean()),
            "min_length": int(lengths.min()),
            "max_length": int(lengths.max()),
            "unique_count": int(series.nunique())
        }


# ============================================================================
# RELATIONSHIP ANALYZER
# ============================================================================

class RelationshipAnalyzer:
    """Analyzes relationships between columns."""
    
    @staticmethod
    def analyze(df: pd.DataFrame, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze all relationships."""
        results = {
            "correlations": [],
            "categorical_numeric": [],
            "time_series": []
        }
        
        numeric_cols = [col for col, s in schema.items() if s.inferred_type == "numeric"]
        categorical_cols = [col for col, s in schema.items() if s.inferred_type == "categorical"]
        datetime_cols = [col for col, s in schema.items() if s.inferred_type == "datetime"]
        
        if len(numeric_cols) >= 2:
            results["correlations"] = RelationshipAnalyzer._analyze_correlations(df[numeric_cols])
        
        if categorical_cols and numeric_cols:
            results["categorical_numeric"] = RelationshipAnalyzer._analyze_categorical_numeric(
                df, categorical_cols[:3], numeric_cols[:3]
            )
        
        if datetime_cols and numeric_cols:
            results["time_series"] = RelationshipAnalyzer._analyze_time_series(
                df, datetime_cols[:2], numeric_cols[:3]
            )
        
        return results
    
    @staticmethod
    def _analyze_correlations(df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Analyze correlations between numeric columns."""
        correlations = []
        pearson_corr = df.corr(method='pearson')
        spearman_corr = df.corr(method='spearman')
        
        for col1, col2 in combinations(df.columns, 2):
            pearson_val = pearson_corr.loc[col1, col2]
            spearman_val = spearman_corr.loc[col1, col2]
            
            if abs(pearson_val) > 0.7 or abs(spearman_val) > 0.7:
                correlations.append({
                    "column1": col1,
                    "column2": col2,
                    "pearson": round(float(pearson_val), 3),
                    "spearman": round(float(spearman_val), 3),
                    "strength": "strong" if abs(pearson_val) > 0.7 else "moderate"
                })
        
        return correlations
    
    @staticmethod
    def _analyze_categorical_numeric(df: pd.DataFrame, categorical_cols: List[str], 
                                     numeric_cols: List[str]) -> List[Dict[str, Any]]:
        """Analyze categorical vs numeric relationships."""
        results = []
        
        for cat_col in categorical_cols:
            for num_col in numeric_cols:
                if df[cat_col].nunique() > 50:
                    continue
                
                grouped = df.groupby(cat_col)[num_col].agg(['mean', 'count'])
                grouped = grouped[grouped['count'] >= 5]
                
                if len(grouped) >= 2:
                    groups = [df[df[cat_col] == cat][num_col].dropna() for cat in grouped.index]
                    try:
                        f_stat, p_value = stats.f_oneway(*groups)
                        if p_value < 0.05:
                            results.append({
                                "categorical": cat_col,
                                "numeric": num_col,
                                "f_statistic": round(float(f_stat), 3),
                                "p_value": round(float(p_value), 5),
                                "significant": True
                            })
                    except Exception:
                        pass
        
        return results
    
    @staticmethod
    def _analyze_time_series(df: pd.DataFrame, datetime_cols: List[str], 
                            numeric_cols: List[str]) -> List[Dict[str, Any]]:
        """Detect time series patterns."""
        results = []
        
        for date_col in datetime_cols:
            df_temp = df.copy()
            df_temp[date_col] = pd.to_datetime(df_temp[date_col], errors='coerce')
            df_temp = df_temp.dropna(subset=[date_col])
            
            if len(df_temp) < 10:
                continue
            
            df_temp = df_temp.sort_values(date_col)
            
            for num_col in numeric_cols:
                if df_temp[num_col].isna().sum() > len(df_temp) * 0.5:
                    continue
                
                trend = RelationshipAnalyzer._detect_trend(df_temp[num_col].values)
                first_third = df_temp[num_col].iloc[:len(df_temp)//3].mean()
                last_third = df_temp[num_col].iloc[-len(df_temp)//3:].mean()
                
                if first_third != 0:
                    pct_change = ((last_third - first_third) / abs(first_third)) * 100
                else:
                    pct_change = 0
                
                results.append({
                    "datetime_column": date_col,
                    "numeric_column": num_col,
                    "trend": trend,
                    "percent_change": round(float(pct_change), 2)
                })
        
        return results
    
    @staticmethod
    def _detect_trend(values: np.ndarray) -> str:
        """Detect trend direction."""
        if len(values) < 3:
            return "stable"
        
        x = np.arange(len(values))
        valid_idx = ~np.isnan(values)
        
        if valid_idx.sum() < 3:
            return "stable"
        
        slope, _, _, _, _ = stats.linregress(x[valid_idx], values[valid_idx])
        
        if abs(slope) < 0.01 * np.nanstd(values):
            return "stable"
        elif slope > 0:
            return "up"
        else:
            return "down"


# ============================================================================
# INSIGHT GENERATOR
# ============================================================================

class InsightGenerator:
    """Generates human-readable insights."""
    
    @staticmethod
    def generate(schema: Dict[str, Any], profile: Dict[str, Any], 
                relationships: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate all insights."""
        insights = []
        insights.extend(InsightGenerator._data_quality_insights(schema))
        insights.extend(InsightGenerator._distribution_insights(schema, profile))
        insights.extend(InsightGenerator._correlation_insights(relationships))
        insights.extend(InsightGenerator._trend_insights(relationships))
        insights.extend(InsightGenerator._categorical_insights(schema, profile))
        return insights
    
    @staticmethod
    def _data_quality_insights(schema: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Data quality insights."""
        insights = []
        for col, col_schema in schema.items():
            missing_pct = col_schema.missing_percentage
            if missing_pct > 50:
                insights.append({
                    "type": "data_quality",
                    "description": f"Column '{col}' contains {missing_pct}% missing values (very high)",
                    "column": col,
                    "metric": missing_pct,
                    "severity": "high"
                })
            elif missing_pct > 20:
                insights.append({
                    "type": "data_quality",
                    "description": f"Column '{col}' contains {missing_pct}% missing values",
                    "column": col,
                    "metric": missing_pct,
                    "severity": "medium"
                })
        return insights
    
    @staticmethod
    def _distribution_insights(schema: Dict[str, Any], profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Distribution insights."""
        insights = []
        for col, col_schema in schema.items():
            if col_schema.inferred_type != "numeric" or col not in profile:
                continue
            
            col_profile = profile[col]
            if "error" in col_profile:
                continue
            
            outlier_pct = col_profile.get("outlier_percentage", 0)
            if outlier_pct > 10:
                insights.append({
                    "type": "outlier",
                    "description": f"Column '{col}' has {outlier_pct}% outliers detected",
                    "column": col,
                    "metric": outlier_pct,
                    "severity": "medium"
                })
            
            skewness = abs(col_profile.get("skewness", 0))
            if skewness > 1:
                direction = "right" if col_profile.get("skewness", 0) > 0 else "left"
                insights.append({
                    "type": "distribution",
                    "description": f"Column '{col}' is {direction}-skewed (skew: {col_profile.get('skewness', 0):.2f})",
                    "column": col,
                    "metric": col_profile.get("skewness", 0),
                    "severity": "low"
                })
        
        return insights
    
    @staticmethod
    def _correlation_insights(relationships: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Correlation insights."""
        insights = []
        for corr in relationships.get("correlations", []):
            pearson = corr["pearson"]
            direction = "positive" if pearson > 0 else "negative"
            insights.append({
                "type": "correlation",
                "description": f"Strong {direction} correlation between '{corr['column1']}' and '{corr['column2']}' (r={pearson:.2f})",
                "columns": [corr['column1'], corr['column2']],
                "metric": abs(pearson),
                "severity": "medium"
            })
        return insights
    
    @staticmethod
    def _trend_insights(relationships: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Trend insights."""
        insights = []
        for ts in relationships.get("time_series", []):
            trend = ts["trend"]
            pct_change = ts["percent_change"]
            
            if trend != "stable" and abs(pct_change) > 10:
                direction = "increased" if pct_change > 0 else "decreased"
                insights.append({
                    "type": "trend",
                    "description": f"'{ts['numeric_column']}' {direction} by {abs(pct_change):.1f}% over time",
                    "column": ts['numeric_column'],
                    "metric": pct_change,
                    "severity": "medium" if abs(pct_change) > 30 else "low"
                })
        
        return insights
    
    @staticmethod
    def _categorical_insights(schema: Dict[str, Any], profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Categorical insights."""
        insights = []
        for col, col_schema in schema.items():
            if col_schema.inferred_type != "categorical" or col not in profile:
                continue
            
            col_profile = profile[col]
            if "error" in col_profile:
                continue
            
            mode_pct = col_profile.get("mode_percentage", 0)
            if mode_pct > 60:
                insights.append({
                    "type": "distribution",
                    "description": f"'{col_profile['mode']}' dominates '{col}' with {mode_pct}% of values",
                    "column": col,
                    "metric": mode_pct,
                    "severity": "low"
                })
        
        return insights


# ============================================================================
# VISUALIZATION ENGINE
# ============================================================================

class VisualizationEngine:
    """Creates visualizations."""
    
    @staticmethod
    def generate_charts(df: pd.DataFrame, schema: Dict[str, Any], 
                       profile: Dict[str, Any], relationships: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate all charts."""
        charts = []
        charts.extend(VisualizationEngine._create_distribution_charts(df, schema, profile))
        charts.extend(VisualizationEngine._create_categorical_charts(df, schema))
        charts.extend(VisualizationEngine._create_time_series_charts(df, relationships))
        charts.extend(VisualizationEngine._create_correlation_charts(df, schema))
        return charts
    
    @staticmethod
    def _create_distribution_charts(df: pd.DataFrame, schema: Dict[str, Any], 
                                    profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Distribution charts."""
        charts = []
        numeric_cols = [col for col, s in schema.items() if s.inferred_type == "numeric"]
        
        for col in numeric_cols[:3]:
            fig = px.histogram(df, x=col, title=f"Distribution of {col}", nbins=30)
            fig.update_layout(showlegend=False)
            charts.append({
                "type": "histogram",
                "title": f"Distribution of {col}",
                "figure": fig,
                "filename": f"histogram_{col}.html"
            })
            
            if col in profile and profile[col].get("outlier_percentage", 0) > 0:
                fig_box = px.box(df, y=col, title=f"Outliers: {col}")
                charts.append({
                    "type": "boxplot",
                    "title": f"Outliers: {col}",
                    "figure": fig_box,
                    "filename": f"boxplot_{col}.html"
                })
        
        return charts
    
    @staticmethod
    def _create_categorical_charts(df: pd.DataFrame, schema: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Categorical charts."""
        charts = []
        categorical_cols = [col for col, s in schema.items() 
                          if s.inferred_type == "categorical" and s.cardinality == "low"]
        numeric_cols = [col for col, s in schema.items() if s.inferred_type == "numeric"]
        
        if categorical_cols and numeric_cols:
            cat_col = categorical_cols[0]
            num_col = numeric_cols[0]
            grouped = df.groupby(cat_col)[num_col].mean().sort_values(ascending=False).head(10)
            
            fig = go.Figure(data=[go.Bar(x=grouped.index, y=grouped.values)])
            fig.update_layout(
                title=f"Average {num_col} by {cat_col}",
                xaxis_title=cat_col,
                yaxis_title=f"Average {num_col}"
            )
            charts.append({
                "type": "bar",
                "title": f"Average {num_col} by {cat_col}",
                "figure": fig,
                "filename": f"bar_{cat_col}_{num_col}.html"
            })
        
        return charts
    
    @staticmethod
    def _create_time_series_charts(df: pd.DataFrame, relationships: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Time series charts."""
        charts = []
        for ts in relationships.get("time_series", [])[:2]:
            date_col = ts["datetime_column"]
            num_col = ts["numeric_column"]
            
            df_temp = df[[date_col, num_col]].copy()
            df_temp[date_col] = pd.to_datetime(df_temp[date_col], errors='coerce')
            df_temp = df_temp.dropna().sort_values(date_col)
            
            fig = px.line(df_temp, x=date_col, y=num_col, title=f"{num_col} over Time")
            charts.append({
                "type": "line",
                "title": f"{num_col} over Time",
                "figure": fig,
                "filename": f"timeseries_{num_col}.html"
            })
        
        return charts
    
    @staticmethod
    def _create_correlation_charts(df: pd.DataFrame, schema: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Correlation heatmap."""
        charts = []
        numeric_cols = [col for col, s in schema.items() if s.inferred_type == "numeric"]
        
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr()
            
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0
            ))
            fig.update_layout(title="Correlation Heatmap")
            charts.append({
                "type": "heatmap",
                "title": "Correlation Heatmap",
                "figure": fig,
                "filename": "correlation_heatmap.html"
            })
        
        return charts


# ============================================================================
# MAIN ANALYZER
# ============================================================================

class TableAnalyzer:
    """Main analysis orchestrator."""
    
    @staticmethod
    def analyze(input_data: Union[pd.DataFrame, str, Path]) -> Dict[str, Any]:
        """Run complete analysis pipeline."""
        print("\n" + "="*80)
        print("AUTOMATED TABLE ANALYSIS")
        print("="*80)
        
        start_time = time.time()
        
        print("\n[1/7] Loading data...")
        df = DataLoader.load(input_data)
        print(f"      ✓ Loaded {len(df):,} rows × {len(df.columns)} columns")
        
        print("\n[2/7] Inferring schema...")
        schema = SchemaInferrer.infer_schema(df)
        print(f"      ✓ Analyzed {len(schema)} columns")
        
        print("\n[3/7] Converting data types...")
        df = SchemaInferrer.convert_types(df, schema)
        print(f"      ✓ Type conversion complete")
        
        print("\n[4/7] Profiling data...")
        profile = DataProfiler.profile(df, schema)
        print(f"      ✓ Generated statistical profiles")
        
        print("\n[5/7] Analyzing relationships...")
        relationships = RelationshipAnalyzer.analyze(df, schema)
        print(f"      ✓ Found {len(relationships['correlations'])} correlations, "
              f"{len(relationships['time_series'])} time series")
        
        print("\n[6/7] Generating insights...")
        insights = InsightGenerator.generate(schema, profile, relationships)
        print(f"      ✓ Generated {len(insights)} insights")
        
        print("\n[7/7] Creating visualizations...")
        charts = VisualizationEngine.generate_charts(df, schema, profile, relationships)
        print(f"      ✓ Generated {len(charts)} visualizations")
        
        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Analysis completed in {elapsed:.2f} seconds")
        print(f"{'='*80}\n")
        
        schema_dict = {col: col_schema.to_dict() for col, col_schema in schema.items()}
        
        return {
            "schema": schema_dict,
            "profile": profile,
            "relationships": relationships,
            "insights": insights,
            "charts": charts,
            "metadata": {
                "total_rows": len(df),
                "total_columns": len(df.columns),
                "analysis_time": round(elapsed, 2)
            }
        }


# ============================================================================
# REPORTER
# ============================================================================

class Reporter:
    """Generate reports and save outputs."""
    
    @staticmethod
    def print_summary(results: Dict[str, Any]) -> None:
        """Print analysis summary to console."""
        print("\n" + "="*80)
        print("ANALYSIS SUMMARY")
        print("="*80)
        
        Reporter._print_schema(results['schema'])
        Reporter._print_insights(results['insights'])
        Reporter._print_relationships(results['relationships'])
        Reporter._print_charts(results['charts'])
        
        print("\n" + "="*80)
    
    @staticmethod
    def _print_schema(schema: Dict[str, Any]) -> None:
        """Print schema table."""
        print(f"\nSCHEMA ({len(schema)} columns):")
        print("-" * 80)
        print(f"{'Column':<30} {'Type':<12} {'Missing %':<10} {'Unique':<10} {'Card.'}")
        print("-" * 80)
        
        for col, info in list(schema.items())[:20]:
            print(f"{col[:28]:<30} {info['inferred_type']:<12} "
                  f"{info['missing_percentage']:<10.1f} {info['unique_count']:<10} "
                  f"{info['cardinality']}")
        
        if len(schema) > 20:
            print(f"... and {len(schema) - 20} more columns")
    
    @staticmethod
    def _print_insights(insights: List[Dict[str, Any]]) -> None:
        """Print insights."""
        print(f"\n\nKEY INSIGHTS ({len(insights)} total):")
        print("-" * 80)
        
        severity_icons = {"high": "🔴", "medium": "🟡", "low": "🟢"}
        
        for i, insight in enumerate(insights[:15], 1):
            icon = severity_icons.get(insight['severity'], "⚪")
            print(f"{i:2d}. {icon} [{insight['type'].upper():12s}] {insight['description']}")
        
        if len(insights) > 15:
            print(f"\n... and {len(insights) - 15} more insights")
    
    @staticmethod
    def _print_relationships(relationships: Dict[str, Any]) -> None:
        """Print relationships."""
        print(f"\n\nRELATIONSHIPS:")
        print("-" * 80)
        
        corr = relationships.get('correlations', [])
        if corr:
            print(f"\nCorrelations ({len(corr)}):")
            for c in corr[:5]:
                print(f"  • {c['column1']} ↔ {c['column2']}: r = {c['pearson']:.3f}")
        
        ts = relationships.get('time_series', [])
        if ts:
            print(f"\nTime Series ({len(ts)}):")
            for t in ts[:5]:
                print(f"  • {t['numeric_column']}: {t['trend']} trend ({t['percent_change']:+.1f}%)")
        
        cat_num = relationships.get('categorical_numeric', [])
        if cat_num:
            print(f"\nCategorical-Numeric Relationships ({len(cat_num)}):")
            for cn in cat_num[:5]:
                print(f"  • {cn['categorical']} → {cn['numeric']} (p = {cn['p_value']:.4f})")
    
    @staticmethod
    def _print_charts(charts: List[Dict[str, Any]]) -> None:
        """Print charts info."""
        print(f"\n\nVISUALIZATIONS ({len(charts)} charts generated):")
        print("-" * 80)
        
        for i, chart in enumerate(charts, 1):
            print(f"{i:2d}. {chart['type'].upper():12s} - {chart['title']}")
    
    @staticmethod
    def save_outputs(results: Dict[str, Any], output_dir: str = "output") -> None:
        """Save all outputs to files."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"\nSaving outputs to '{output_dir}/' directory...")
        
        # Save JSON report
        report_data = {
            "schema": results['schema'],
            "profile": results['profile'],
            "relationships": results['relationships'],
            "insights": results['insights'],
            "metadata": results['metadata']
        }
        
        json_path = output_path / "analysis_report.json"
        with open(json_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        print(f"  ✓ Saved JSON report: {json_path}")
        
        # Save charts
        for chart in results['charts']:
            chart_path = output_path / chart['filename']
            chart['figure'].write_html(str(chart_path))
        
        print(f"  ✓ Saved {len(results['charts'])} HTML charts")
        
        # Save text summary
        summary_path = output_path / "summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:

            original_stdout = sys.stdout
            sys.stdout = f
            Reporter.print_summary(results)
            sys.stdout = original_stdout
        print(f"  ✓ Saved text summary: {summary_path}")
        
        print(f"\n✅ All outputs saved successfully!")


# ============================================================================
# SAMPLE DATA GENERATOR
# ============================================================================

def create_sample_data() -> pd.DataFrame:
    """Create sample dataset for demonstration."""
    np.random.seed(42)
    n_rows = 1000
    
    dates = pd.date_range(start='2023-01-01', periods=n_rows, freq='D')
    
    df = pd.DataFrame({
        'date': dates,
        'sales': np.random.normal(1000, 200, n_rows) + np.linspace(0, 300, n_rows),
        'revenue': np.random.normal(5000, 1000, n_rows),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], n_rows),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_rows),
        'is_weekend': [d.weekday() >= 5 for d in dates],
        'customer_count': np.random.randint(50, 200, n_rows),
        'discount_rate': np.random.uniform(0, 0.3, n_rows),
        'product_rating': np.random.choice([1, 2, 3, 4, 5], n_rows, p=[0.05, 0.1, 0.2, 0.35, 0.3])
    })
    
    # Create correlation
    df['revenue'] = df['sales'] * 5 + np.random.normal(0, 500, n_rows)
    
    # Add missing values
    df.loc[np.random.choice(n_rows, 50, replace=False), 'sales'] = np.nan
    df.loc[np.random.choice(n_rows, 30, replace=False), 'revenue'] = np.nan
    
    return df


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main execution function."""
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        print(f"\nAnalyzing file: {input_file}")
        results = TableAnalyzer.analyze(input_file)
    else:
        print("\nNo file provided. Creating sample dataset...")
        sample_df = create_sample_data()
        print(f"Created sample dataset: {len(sample_df)} rows × {len(sample_df.columns)} columns")
        results = TableAnalyzer.analyze(sample_df)
    
    # Print summary to console
    Reporter.print_summary(results)
    
    # Save all outputs
    Reporter.save_outputs(results)
    
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("1. View the JSON report: output/analysis_report.json")
    print("2. Open HTML charts in your browser from the output/ folder")
    print("3. Read the text summary: output/summary.txt")
    print("\nTo analyze your own data:")
    print("  python table_analyzer.py your_data.csv")
    print("  python table_analyzer.py your_data.xlsx")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()