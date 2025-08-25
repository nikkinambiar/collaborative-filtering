# 🎯 Advanced Collaborative Filtering Analysis System

A comprehensive Python-based collaborative filtering system that provides user-item recommendations, similarity analysis, sparse matrix operations, and ACR (Annual Contract Revenue) growth analysis with Excel processing capabilities.

## 📋 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [System Architecture](#-system-architecture)
- [Data Processing](#-data-processing)
- [Interactive Recommendations](#-interactive-recommendations)
- [ACR Growth Analysis](#-acr-growth-analysis)
- [Output Files](#-output-files)
- [Configuration](#-configuration)
- [Technical Details](#-technical-details)
- [Troubleshooting](#-troubleshooting)

## 🚀 Features

### Core Collaborative Filtering
- **ALS (Alternating Least Squares)** algorithm implementation
- **User-based and Item-based** similarity calculations
- **Cosine similarity** analysis
- **Sparse matrix** operations and analysis
- **Interactive recommendation system** with dual insights

### Advanced Analytics
- **ACR Growth MoM** (Month-over-Month) processing
- **Excel multi-sheet** data processing (.xlsx/.xls support)
- **Comprehensive similarity reports** with statistical analysis
- **CSV/Excel export** functionality
- **Performance optimization** for large datasets

### Interactive Features
- **Dual recommendation system**: Get both user similarities and item recommendations
- **Real-time CSV downloads** with timestamped files
- **User-friendly interface** with clear navigation
- **Error handling** with detailed feedback

## 🔧 Installation

### Prerequisites
```bash
pip install pandas numpy scipy scikit-learn implicit openpyxl xlrd pathlib datetime
```

### Required Libraries
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `scipy` - Sparse matrix operations
- `scikit-learn` - Machine learning utilities
- `implicit` - ALS collaborative filtering
- `openpyxl` - Excel file processing (.xlsx)
- `xlrd` - Excel file processing (.xls)

### Setup
1. Clone or download the `collaborativefiltering.py` file
2. Ensure all dependencies are installed
3. Create the downloads directory structure (auto-created by system):
   ```
   C:\Users\pramadasan\Downloads\CollaborativeFilter\Reports\
   ```

## 💻 Usage

### Basic Execution
```bash
python collaborativefiltering.py
```

### Menu Options

#### 1. Standard Collaborative Filtering
- **Manual column selection** for User, Item, and Rating columns
- **ALS algorithm** with configurable parameters
- **Comprehensive similarity analysis**
- **Statistical reports** and visualizations

#### 2. Load Pre-configured File
- **Automatic processing** of previously configured datasets
- **Quick analysis** with saved column mappings
- **Batch processing** capabilities

#### 3. ACR Growth MoM Processing
- **Excel multi-sheet processing**
- **Growth calculations**: `(Export2_ACR - Export1_ACR) / Export1_ACR`
- **Data validation** and cleansing
- **Lookup operations** between datasets

#### 4. Interactive Recommendations
- **Dual recommendation system**
- **Real-time CSV downloads**
- **Top 50 similar users/items**
- **Comprehensive analytics**

## 🏗️ System Architecture

### Data Flow
```
Input Data (CSV/Excel) 
    ↓
Column Selection & Validation
    ↓
Sparse Matrix Creation
    ↓
ALS Algorithm Processing
    ↓
Similarity Matrix Generation
    ↓
Interactive Recommendations
    ↓
Report Generation & Export
```

### Core Components

#### 1. Data Processing Engine
- **Multi-format support** (CSV, Excel .xlsx/.xls)
- **Automatic format detection** (OLE2 format handling)
- **Data validation** and cleansing
- **Column mapping** and configuration

#### 2. Collaborative Filtering Engine
- **ALS implementation** using implicit library
- **User-item matrix** construction
- **Similarity calculations** (cosine, Euclidean)
- **Matrix factorization** optimization

#### 3. Analytics Engine
- **Statistical analysis** (mean, std, distribution)
- **Performance metrics** calculation
- **Similarity categorization**
- **Business recommendations**

#### 4. Export System
- **Multi-format export** (CSV, Excel)
- **Timestamped files** for version control
- **Organized directory structure**
- **Comprehensive reporting**

## 📊 Data Processing

### Supported File Formats
- **CSV files** (comma-separated values)
- **Excel files** (.xlsx, .xls with automatic engine detection)
- **Large datasets** (optimized for 60K+ records)

### Column Requirements
- **User Column**: Unique user identifiers
- **Item Column**: Unique item/product identifiers  
- **Rating Column**: Numerical values (ratings, purchases, interactions)

### Data Validation
- **Missing value** detection and handling
- **Data type** validation and conversion
- **Duplicate record** identification
- **Statistical summary** generation

## 🎯 Interactive Recommendations

### User Query (Option 1)
When you select a user, the system provides:

1. **👥 Top 50 Similar Users**
   - Users with similar preferences
   - Similarity scores and categories
   - Behavioral pattern analysis

2. **🛍️ Top 50 Recommended Items**
   - Items the user might like
   - Based on current user preferences
   - Cross-selling opportunities

### Item Query (Option 2)
When you select an item, the system provides:

1. **🛍️ Top 50 Similar Items**
   - Items with similar characteristics
   - Market positioning analysis
   - Product recommendations

2. **👥 Top 50 Potential Users**
   - Users who might like this item
   - Target audience identification
   - Marketing opportunities

### CSV Downloads
All recommendations are automatically saved:
- `User_{ID}_SimilarUsers_{timestamp}.csv`
- `User_{ID}_RecommendedItems_{timestamp}.csv`
- `Item_{ID}_SimilarItems_{timestamp}.csv`
- `Item_{ID}_PotentialUsers_{timestamp}.csv`

## 📈 ACR Growth Analysis

### Purpose
Analyze Monthly Recurring Revenue (MRR) growth between two Excel datasets.

### Process Flow
1. **Load two Excel files** (Export1 and Export2)
2. **Multi-sheet processing** with automatic detection
3. **Data matching** using lookup operations
4. **Growth calculation**: `(Export2_ACR - Export1_ACR) / Export1_ACR * 100`
5. **Statistical analysis** and reporting

### Features
- **94%+ match accuracy** in data processing
- **Automatic column detection** for ACR data
- **Growth categorization** (High, Medium, Low growth)
- **Comprehensive reporting** with Excel output

## 📁 Output Files

### Standard Reports
```
CollaborativeFilter/Reports/
├── {Method}_UserSimilarity_{timestamp}.csv
├── {Method}_ItemSimilarity_{timestamp}.csv  
├── {Method}_Statistics_{timestamp}.xlsx
├── {Method}_ComprehensiveReport_{timestamp}.xlsx
└── SparseMatrix_Analysis_{timestamp}.csv
```

### Interactive Recommendations
```
CollaborativeFilter/Reports/
├── User_{UserID}_SimilarUsers_{timestamp}.csv
├── User_{UserID}_RecommendedItems_{timestamp}.csv
├── Item_{ItemID}_SimilarItems_{timestamp}.csv
└── Item_{ItemID}_PotentialUsers_{timestamp}.csv
```

### ACR Growth Reports
```
CollaborativeFilter/Reports/
├── ACR_Growth_Analysis_{timestamp}.xlsx
├── ACR_Statistics_{timestamp}.csv
└── ACR_GrowthDistribution_{timestamp}.xlsx
```

## ⚙️ Configuration

### ALS Parameters
- **Factors**: 50 (latent features)
- **Regularization**: 0.01
- **Iterations**: 20
- **Alpha**: 40 (confidence scaling)

### Similarity Thresholds
- **Very High**: ≥ 0.8
- **High**: 0.6 - 0.8
- **Medium**: 0.4 - 0.6
- **Low**: 0.2 - 0.4
- **Very Low**: < 0.2

### Processing Limits
- **Top similarity pairs**: 50 per query
- **User item analysis**: Top 5 user items
- **Item user analysis**: Top 10 item users
- **Export size limit**: 10,000 pairs for CSV

## 🔧 Technical Details

### Performance Optimization
- **Sparse matrix operations** for memory efficiency
- **Vectorized computations** using NumPy
- **Batch processing** for large datasets
- **Memory management** for 60K+ records

### Algorithm Implementation
- **Matrix Factorization**: ALS algorithm from implicit library
- **Similarity Calculation**: Cosine similarity with sklearn
- **Data Structures**: Scipy sparse matrices (CSR format)
- **Optimization**: Upper triangle processing to avoid duplicates

### Error Handling
- **Comprehensive exception handling** with detailed messages
- **Data validation** at each processing stage
- **Graceful degradation** for missing data
- **User-friendly error reporting**

### Memory Management
- **Sparse matrix storage** for large datasets
- **Chunked processing** for Excel files
- **Garbage collection** optimization
- **Memory usage monitoring**

## 🐛 Troubleshooting

### Common Issues

#### Excel File Errors
```
Error: Missing optional dependency 'xlrd'
Solution: pip install xlrd openpyxl
```

#### Memory Issues
```
Error: Memory error with large datasets
Solution: Reduce dataset size or increase system RAM
```

#### Column Not Found
```
Error: Missing columns in dataset
Solution: Verify column names and data structure
```

#### Permission Errors
```
Error: Cannot write to downloads folder
Solution: Check folder permissions and path existence
```

### Performance Tips

1. **Optimize Dataset Size**
   - Remove unnecessary columns
   - Filter to relevant date ranges
   - Sample large datasets for testing

2. **Memory Management**
   - Close other applications during processing
   - Monitor system memory usage
   - Use 64-bit Python for large datasets

3. **File Handling**
   - Ensure Excel files are not open during processing
   - Use consistent file naming conventions
   - Backup data before processing

## 📊 Example Usage

### Basic Collaborative Filtering
```python
# Run the system
python collaborativefiltering.py

# Select option 1 - Standard Collaborative Filtering
# Choose your CSV/Excel file
# Select User, Item, Rating columns
# View comprehensive similarity analysis
```

### Interactive Recommendations
```python
# After processing, select option 4
# Choose user or item query
# Enter specific user/item ID
# Get dual recommendations with CSV downloads
```

### ACR Growth Analysis
```python
# Select option 3 - ACR Growth MoM
# Load two Excel files (Export1 and Export2)
# View growth calculations and statistics
# Export results to Excel
```

## 🎁 Key Benefits

### Business Intelligence
- **Customer segmentation** through user similarity
- **Product recommendations** for cross-selling
- **Market analysis** through item similarity
- **Revenue growth tracking** with ACR analysis

### Technical Advantages
- **Scalable architecture** for large datasets
- **Multiple algorithm support** (ALS, cosine similarity)
- **Comprehensive reporting** with multiple formats
- **Interactive analysis** with real-time results

### User Experience
- **Intuitive interface** with clear navigation
- **Automated processing** with minimal configuration
- **Detailed feedback** and error handling
- **Flexible export options** for further analysis

---

## 📝 Notes

- **File paths** are automatically created if they don't exist
- **Timestamps** are added to all output files to prevent overwrites
- **Large datasets** may take several minutes to process
- **Excel files** should be closed during processing to avoid conflicts

## 🔄 Version History

- **v1.0**: Initial collaborative filtering implementation
- **v1.1**: Added ACR Growth MoM analysis
- **v1.2**: Implemented interactive recommendation system
- **v1.3**: Enhanced dual recommendations with CSV exports
- **v1.4**: Added comprehensive error handling and optimization

---

**System Location**: `C:\Users\pramadasan\experiment\CollaborativeFilteringAnlaysis\collaborativefiltering.py`  
**Created by**: Collaborative Filtering Analysis System  
**Last Updated**: August 24, 2025  
**Python Version**: 3.7+  
**License**: Internal Use
