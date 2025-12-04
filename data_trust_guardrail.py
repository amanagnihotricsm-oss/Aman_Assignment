# ==========================================
# DATA TRUST GUARDRAIL SYSTEM
# Real-Time Anomaly Detection for Customer Acquisition Pipeline
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from faker import Faker
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import random
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Reproducibility
np.random.seed(42)
fake = Faker()

# ==========================================
# CONFIGURATION MANAGEMENT
# ==========================================
class DataQualityConfig:
    """
    Centralized configuration for all quality checks and thresholds.
    Designed for easy adaptation across different business domains.
    """
    
    # Technical Data Quality Thresholds
    TDQ_MAX_NULL_RATE = 0.01  # Allow up to 1% nulls in non-critical fields
    TDQ_FRESHNESS_THRESHOLD_HOURS = 24
    
    # Business Data Quality Rules
    BDQ_MIN_AGE = 18
    BDQ_MAX_AGE = 100
    BDQ_MIN_INCOME = 0
    BDQ_MAX_INCOME = 500000
    BDQ_MIN_SESSION_DURATION = 0
    
    # ML Anomaly Detection Parameters
    ML_ZSCORE_THRESHOLD = 3.0
    ML_ISOLATION_FOREST_CONTAMINATION = 0.02  # Expect 2% anomalies
    ML_ROLLING_WINDOW_HOURS = 24
    
    # Reporting
    CRITICAL_THRESHOLD = 0.05  # 5% failure rate triggers critical alert

# ==========================================
# DATA GENERATION ENGINE
# ==========================================
def generate_acquisition_data(n_visitors=5000):
    """
    Generates synthetic customer acquisition pipeline data.
    Simulates real-world scenario with visitors, applications, and account openings.
    Intentionally injects various anomaly types for detection testing.
    """
    
    print(f"Generating synthetic pipeline data: {n_visitors} visitors")
    
    start_date = datetime.now() - timedelta(days=7)
    visitors = []
    
    # Stage 1: Visitor Traffic
    for _ in range(n_visitors):
        visit_time = start_date + timedelta(minutes=random.randint(0, 10000))
        visitors.append({
            'visitor_id': fake.uuid4(),
            'visit_timestamp': visit_time,
            'source': random.choice(['google', 'facebook', 'direct', 'affiliate', 'email']),
            'device': random.choice(['mobile', 'desktop', 'tablet']),
            'session_duration_sec': np.random.exponential(120),
            'pages_viewed': np.random.poisson(5)
        })
    
    df_visitors = pd.DataFrame(visitors)
    
    # Stage 2: Application Submissions (20% conversion)
    df_apps = df_visitors.sample(frac=0.2).copy()
    df_apps['application_id'] = [fake.uuid4() for _ in range(len(df_apps))]
    df_apps['application_timestamp'] = df_apps['visit_timestamp'] + pd.to_timedelta(
        np.random.randint(5, 120, size=len(df_apps)), unit='m'
    )
    df_apps['reported_income'] = np.random.normal(50000, 15000, len(df_apps))
    df_apps['age'] = np.random.randint(18, 70, len(df_apps))
    df_apps['credit_score'] = np.random.normal(680, 80, len(df_apps))
    
    # Stage 3: Account Openings (30% approval rate)
    df_accounts = df_apps.sample(frac=0.3).copy()
    df_accounts['account_id'] = [fake.uuid4() for _ in range(len(df_accounts))]
    df_accounts['account_opening_timestamp'] = df_accounts['application_timestamp'] + pd.to_timedelta(
        np.random.randint(60, 480, size=len(df_accounts)), unit='m'
    )
    df_accounts['initial_deposit'] = np.random.uniform(100, 5000, len(df_accounts))
    
    # INJECT ANOMALIES FOR TESTING
    
    # TDQ-1: Missing Primary Keys
    df_visitors.iloc[0:5, df_visitors.columns.get_loc('visitor_id')] = None
    
    # TDQ-2: Missing Critical Fields
    df_apps.iloc[10:15, df_apps.columns.get_loc('reported_income')] = None
    
    # BDQ-1: Temporal Logic Violations (Application before Visit)
    bad_temporal_idx = df_apps.sample(10).index
    df_apps.loc[bad_temporal_idx, 'application_timestamp'] = \
        df_apps.loc[bad_temporal_idx, 'visit_timestamp'] - pd.to_timedelta(1, unit='D')
    
    # BDQ-2: Business Rule Violations (Invalid Age)
    df_apps.iloc[20:23, df_apps.columns.get_loc('age')] = np.random.choice([15, 105, 200], 3)
    
    # BDQ-3: Income Range Violations
    df_apps.iloc[30:33, df_apps.columns.get_loc('reported_income')] = -50000
    
    # ML-1: Bot Attack (Traffic Spike)
    spike_time = start_date + timedelta(days=3, hours=12)
    bot_visitors = [{
        'visitor_id': fake.uuid4(),
        'visit_timestamp': spike_time + timedelta(seconds=i),
        'source': 'direct',
        'device': 'desktop',
        'session_duration_sec': random.uniform(0.5, 2),
        'pages_viewed': 1
    } for i in range(500)]
    df_visitors = pd.concat([df_visitors, pd.DataFrame(bot_visitors)], ignore_index=True)
    
    # ML-2: Fraudulent Application Patterns
    fraud_idx = df_apps.sample(8).index
    df_apps.loc[fraud_idx, 'reported_income'] = np.random.uniform(800000, 999999, len(fraud_idx))
    df_apps.loc[fraud_idx, 'session_duration_sec'] = np.random.uniform(1, 5, len(fraud_idx))
    df_apps.loc[fraud_idx, 'credit_score'] = np.random.uniform(300, 400, len(fraud_idx))
    
    print(f"Generated {len(df_visitors)} visitors, {len(df_apps)} applications, {len(df_accounts)} accounts")
    
    return df_visitors, df_apps, df_accounts

# ==========================================
# CORE SOLUTION: DATA TRUST GUARDRAIL
# ==========================================
class DataTrustGuardrail:
    """
    Comprehensive data quality and anomaly detection framework.
    Validates data engineering outputs and protects downstream product teams.
    """
    
    def __init__(self, df_visitors, df_apps, df_accounts, config=DataQualityConfig()):
        self.df_visitors = df_visitors
        self.df_apps = df_apps
        self.df_accounts = df_accounts
        self.config = config
        
        self.issues = []
        self.metrics = {
            'tdq_checks': 0,
            'tdq_failures': 0,
            'bdq_checks': 0,
            'bdq_failures': 0,
            'ml_anomalies': 0,
            'total_records': len(df_visitors) + len(df_apps) + len(df_accounts)
        }
        
    def run_tdq_checks(self):
        """
        Technical Data Quality Validation
        Ensures structural integrity and completeness of data
        """
        print("Running Technical Data Quality (TDQ) checks...")
        
        # Check 1: Primary Key Completeness
        null_visitor_ids = self.df_visitors['visitor_id'].isnull().sum()
        self.metrics['tdq_checks'] += 1
        if null_visitor_ids > 0:
            self.metrics['tdq_failures'] += 1
            severity = 'CRITICAL' if null_visitor_ids > 10 else 'WARNING'
            self.issues.append({
                'category': 'TDQ',
                'severity': severity,
                'check': 'Primary Key Integrity',
                'description': f'Found {null_visitor_ids} null visitor IDs',
                'impact': 'Cannot track visitor journey or attribute conversions',
                'recommendation': 'Investigate upstream data collection; implement NOT NULL constraint'
            })
        
        # Check 2: Application Critical Fields
        null_income = self.df_apps['reported_income'].isnull().sum()
        self.metrics['tdq_checks'] += 1
        if null_income > 0:
            self.metrics['tdq_failures'] += 1
            self.issues.append({
                'category': 'TDQ',
                'severity': 'CRITICAL',
                'check': 'Critical Field Completeness',
                'description': f'{null_income} applications missing income data',
                'impact': 'Cannot process risk assessment or credit decisions',
                'recommendation': 'Make income field mandatory in application form'
            })
        
        # Check 3: Data Freshness
        latest_timestamp = self.df_visitors['visit_timestamp'].max()
        hours_old = (datetime.now() - latest_timestamp).total_seconds() / 3600
        self.metrics['tdq_checks'] += 1
        if hours_old > self.config.TDQ_FRESHNESS_THRESHOLD_HOURS:
            self.metrics['tdq_failures'] += 1
            self.issues.append({
                'category': 'TDQ',
                'severity': 'WARNING',
                'check': 'Data Freshness',
                'description': f'Latest data is {hours_old:.1f} hours old',
                'impact': 'Real-time dashboards showing stale information',
                'recommendation': 'Check data pipeline job scheduler and dependencies'
            })
        
        print(f"  Completed {self.metrics['tdq_checks']} TDQ checks")
        
    def run_bdq_checks(self):
        """
        Business Data Quality Validation
        Enforces domain-specific rules and logical consistency
        """
        print("Running Business Data Quality (BDQ) checks...")
        
        # Check 1: Temporal Consistency (Journey Flow)
        # Need to get the original visit timestamp from visitors table
        visitor_timestamps = self.df_visitors[['visitor_id', 'visit_timestamp']].rename(
            columns={'visit_timestamp': 'original_visit_timestamp'}
        )
        merged = self.df_apps.merge(visitor_timestamps, on='visitor_id', how='left')
        temporal_violations = merged[merged['application_timestamp'] < merged['original_visit_timestamp']]
        
        self.metrics['bdq_checks'] += 1
        if len(temporal_violations) > 0:
            self.metrics['bdq_failures'] += 1
            self.issues.append({
                'category': 'BDQ',
                'severity': 'CRITICAL',
                'check': 'Temporal Logic',
                'description': f'{len(temporal_violations)} applications have timestamp before visit',
                'impact': 'Impossible customer journey; breaks attribution models',
                'recommendation': 'Audit timestamp generation logic in application service'
            })
        
        # Check 2: Age Range Validation
        invalid_age = self.df_apps[
            (self.df_apps['age'] < self.config.BDQ_MIN_AGE) | 
            (self.df_apps['age'] > self.config.BDQ_MAX_AGE)
        ]
        self.metrics['bdq_checks'] += 1
        if len(invalid_age) > 0:
            self.metrics['bdq_failures'] += 1
            self.issues.append({
                'category': 'BDQ',
                'severity': 'WARNING',
                'check': 'Age Range Validation',
                'description': f'{len(invalid_age)} applications with invalid age values',
                'impact': 'Regulatory compliance risk; inaccurate demographic analysis',
                'recommendation': 'Add client-side and server-side age validation'
            })
        
        # Check 3: Income Range Validation
        invalid_income = self.df_apps[
            (self.df_apps['reported_income'] < self.config.BDQ_MIN_INCOME) |
            (self.df_apps['reported_income'] > self.config.BDQ_MAX_INCOME)
        ]
        self.metrics['bdq_checks'] += 1
        if len(invalid_income) > 0:
            self.metrics['bdq_failures'] += 1
            self.issues.append({
                'category': 'BDQ',
                'severity': 'WARNING',
                'check': 'Income Range Validation',
                'description': f'{len(invalid_income)} applications with out-of-range income',
                'impact': 'Risk model miscalculation; potential fraud indicator',
                'recommendation': 'Implement income bounds check and manual review for outliers'
            })
        
        # Check 4: Conversion Rate Sanity
        conversion_rate = len(self.df_apps) / len(self.df_visitors)
        self.metrics['bdq_checks'] += 1
        if conversion_rate > 0.5 or conversion_rate < 0.05:
            self.metrics['bdq_failures'] += 1
            self.issues.append({
                'category': 'BDQ',
                'severity': 'WARNING',
                'check': 'Conversion Rate Sanity',
                'description': f'Unusual conversion rate: {conversion_rate:.1%}',
                'impact': 'Possible data collection issue or bot traffic',
                'recommendation': 'Review traffic sources and application flow analytics'
            })
        
        print(f"  Completed {self.metrics['bdq_checks']} BDQ checks")
        
    def run_ml_volume_anomaly(self):
        """
        ML-Based Time Series Anomaly Detection
        Identifies unusual traffic patterns that may indicate bot attacks or system failures
        """
        print("Running ML Time Series Anomaly Detection...")
        
        # Prepare hourly aggregation
        df_ts = self.df_visitors.set_index('visit_timestamp').resample('h').size().to_frame(name='count')
        
        # Calculate rolling statistics
        window = self.config.ML_ROLLING_WINDOW_HOURS
        df_ts['rolling_mean'] = df_ts['count'].rolling(window=window, min_periods=1).mean()
        df_ts['rolling_std'] = df_ts['count'].rolling(window=window, min_periods=1).std()
        df_ts['z_score'] = (df_ts['count'] - df_ts['rolling_mean']) / (df_ts['rolling_std'] + 1e-5)
        
        # Detect anomalies
        anomalies = df_ts[df_ts['z_score'] > self.config.ML_ZSCORE_THRESHOLD]
        
        if len(anomalies) > 0:
            self.metrics['ml_anomalies'] += len(anomalies)
            for idx, row in anomalies.iterrows():
                self.issues.append({
                    'category': 'ML-VOLUME',
                    'severity': 'WARNING',
                    'check': 'Traffic Volume Anomaly',
                    'description': f'Unusual spike at {idx}: {row["count"]} visitors (Z-score: {row["z_score"]:.2f})',
                    'impact': 'Possible bot attack, marketing campaign, or data pipeline duplication',
                    'recommendation': 'Investigate traffic source; implement rate limiting if bot attack'
                })
        
        self.ts_data = df_ts
        print(f"  Detected {len(anomalies)} time windows with volume anomalies")
        
    def run_ml_outlier_detection(self):
        """
        ML-Based Behavior Anomaly Detection
        Uses Isolation Forest to identify suspicious application patterns
        """
        print("Running ML Outlier Detection (Isolation Forest)...")
        
        # Feature engineering
        features = ['session_duration_sec', 'reported_income', 'age', 'credit_score']
        data = self.df_apps[features].fillna(self.df_apps[features].median())
        
        # Normalize features
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        # Train Isolation Forest
        iso_forest = IsolationForest(
            contamination=self.config.ML_ISOLATION_FOREST_CONTAMINATION,
            random_state=42,
            n_estimators=100
        )
        self.df_apps['anomaly_score'] = iso_forest.fit_predict(data_scaled)
        self.df_apps['anomaly_probability'] = iso_forest.score_samples(data_scaled)
        
        # Identify outliers
        outliers = self.df_apps[self.df_apps['anomaly_score'] == -1]
        self.metrics['ml_anomalies'] += len(outliers)
        
        if len(outliers) > 0:
            self.issues.append({
                'category': 'ML-BEHAVIOR',
                'severity': 'WARNING',
                'check': 'Behavior Anomaly Detection',
                'description': f'{len(outliers)} applications flagged as high-risk by ML model',
                'impact': 'Potential fraud, data entry errors, or unusual customer segments',
                'recommendation': 'Route flagged applications to manual review queue'
            })
        
        print(f"  Flagged {len(outliers)} applications as behavioral anomalies")
        
    def generate_executive_summary(self):
        """
        Creates comprehensive data quality scorecard for leadership
        """
        total_checks = self.metrics['tdq_checks'] + self.metrics['bdq_checks']
        total_failures = self.metrics['tdq_failures'] + self.metrics['bdq_failures']
        
        health_score = 100 * (1 - total_failures / total_checks) if total_checks > 0 else 100
        
        critical_count = sum(1 for issue in self.issues if issue['severity'] == 'CRITICAL')
        warning_count = sum(1 for issue in self.issues if issue['severity'] == 'WARNING')
        
        status = 'HEALTHY' if critical_count == 0 and warning_count == 0 else \
                 'DEGRADED' if critical_count == 0 else 'CRITICAL'
        
        print("\n" + "="*80)
        print(" DATA QUALITY SCORECARD")
        print("="*80)
        print(f"\n Overall System Status: {status}")
        print(f" Data Health Score: {health_score:.1f}/100")
        print(f"\n Records Analyzed: {self.metrics['total_records']:,}")
        print(f" Quality Checks Executed: {total_checks}")
        print(f" Critical Issues: {critical_count}")
        print(f" Warnings: {warning_count}")
        print(f" ML Anomalies Detected: {self.metrics['ml_anomalies']}")
        
        print("\n" + "="*80)
        print(" ISSUE DETAILS")
        print("="*80)
        
        for i, issue in enumerate(self.issues, 1):
            print(f"\n[{issue['severity']}] {issue['category']}: {issue['check']}")
            print(f"  Finding: {issue['description']}")
            print(f"  Business Impact: {issue['impact']}")
            print(f"  Recommended Action: {issue['recommendation']}")
        
        if not self.issues:
            print("\n No issues detected. All data quality checks passed successfully.")
        
        print("\n" + "="*80)
        
    def generate_visualizations(self):
        """
        Creates executive dashboard with key visualizations
        """
        print("\nGenerating Executive Dashboard...")
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Time Series with Anomalies
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(self.ts_data.index, self.ts_data['count'], 
                label='Hourly Traffic', linewidth=2, color='steelblue')
        anomalies = self.ts_data[self.ts_data['z_score'] > self.config.ML_ZSCORE_THRESHOLD]
        if len(anomalies) > 0:
            ax1.scatter(anomalies.index, anomalies['count'], 
                       color='red', s=150, zorder=5, label='Anomaly Detected', marker='X')
        ax1.set_title('Real-Time Traffic Monitoring (Time Series Analysis)', 
                     fontsize=14, fontweight='bold')
        ax1.set_ylabel('Visitor Count', fontsize=11)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Isolation Forest Results
        ax2 = fig.add_subplot(gs[1, 0])
        scatter_data = self.df_apps.copy()
        scatter_data['color'] = scatter_data['anomaly_score'].map({1: 'Normal', -1: 'Anomaly'})
        
        for category, color in [('Normal', 'steelblue'), ('Anomaly', 'red')]:
            mask = scatter_data['color'] == category
            ax2.scatter(scatter_data[mask]['session_duration_sec'], 
                       scatter_data[mask]['reported_income'],
                       c=color, label=category, alpha=0.6, s=50)
        
        ax2.set_title('Fraud/Risk Detection (Isolation Forest)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Session Duration (Seconds)', fontsize=11)
        ax2.set_ylabel('Reported Income', fontsize=11)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Quality Metrics Bar Chart
        ax3 = fig.add_subplot(gs[1, 1])
        categories = ['TDQ Checks', 'BDQ Checks', 'ML Anomalies']
        values = [self.metrics['tdq_failures'], 
                 self.metrics['bdq_failures'],
                 self.metrics['ml_anomalies']]
        colors = ['#e74c3c', '#e67e22', '#f39c12']
        
        ax3.bar(categories, values, color=colors, alpha=0.8)
        ax3.set_title('Issues by Category', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Count', fontsize=11)
        ax3.grid(True, axis='y', alpha=0.3)
        
        # Plot 4: Data Quality Score Gauge
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis('off')
        
        total_checks = self.metrics['tdq_checks'] + self.metrics['bdq_checks']
        total_failures = self.metrics['tdq_failures'] + self.metrics['bdq_failures']
        health_score = 100 * (1 - total_failures / total_checks) if total_checks > 0 else 100
        
        summary_text = f"""
        DATA QUALITY SUMMARY
        
        Total Records Processed: {self.metrics['total_records']:,}
        Quality Checks Executed: {total_checks}
        
        TDQ Failures: {self.metrics['tdq_failures']} / {self.metrics['tdq_checks']} checks
        BDQ Failures: {self.metrics['bdq_failures']} / {self.metrics['bdq_checks']} checks
        ML Anomalies: {self.metrics['ml_anomalies']} instances
        
        Overall Data Health Score: {health_score:.1f}/100
        """
        
        ax4.text(0.5, 0.5, summary_text, 
                ha='center', va='center', fontsize=12, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
                family='monospace')
        
        plt.savefig('data_quality_dashboard.png', dpi=150, bbox_inches='tight')
        print("  Dashboard saved as 'data_quality_dashboard.png'")
        plt.show()

# ==========================================
# EXECUTION PIPELINE
# ==========================================
def main():
    """
    Main execution flow for the Data Trust Guardrail system
    """
    print("\n" + "="*80)
    print(" DATA TRUST GUARDRAIL SYSTEM - INITIALIZING")
    print("="*80 + "\n")
    
    # Generate synthetic data
    df_visitors, df_apps, df_accounts = generate_acquisition_data(n_visitors=5000)
    
    # Initialize guardrail system
    guardrail = DataTrustGuardrail(df_visitors, df_apps, df_accounts)
    
    # Execute all quality checks
    guardrail.run_tdq_checks()
    guardrail.run_bdq_checks()
    guardrail.run_ml_volume_anomaly()
    guardrail.run_ml_outlier_detection()
    
    # Generate reports
    guardrail.generate_executive_summary()
    guardrail.generate_visualizations()
    
    print("\n" + "="*80)
    print(" EXECUTION COMPLETE")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()