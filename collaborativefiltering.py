import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx
import re
import os
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from datetime import datetime
from pathlib import Path

# ACR Growth Month-over-Month Data Wrangling Function
def process_acr_growth_mom(file_path, sheet1_name="Export1", sheet2_name="Export2", helper_col="Helper", 
                          acr_col_export1="ACR", acr_col_export2="ACR", output_filename=None):
    """
    Process ACR Growth Month-over-Month data from Excel/CSV files
    
    This function:
    1. Loads two sheets/datasets (Export1 and Export2)
    2. Performs lookup mapping from Export2 to Export1 using Helper column
    3. Calculates MoM Growth percentage: (Export2_ACR - Export1_ACR) / Export1_ACR
    4. Saves results as CSV
    5. Returns processed dataframe for collaborative filtering
    
    Parameters:
    file_path: str - Path to Excel file or CSV directory
    sheet1_name: str - Name of first sheet/file (default: "Export1")
    sheet2_name: str - Name of second sheet/file (default: "Export2") 
    helper_col: str - Column name for matching (default: "Helper")
    acr_col_export1: str - ACR column name in Export1 (default: "ACR")
    acr_col_export2: str - ACR column name in Export2 (default: "ACR")
    output_filename: str - Optional custom output filename
    
    Returns:
    pandas.DataFrame - Processed data with MoMGrowth column for collaborative filtering
    """
    try:
        print(f"\n{'='*60}")
        print(f"🔄 PROCESSING ACR GROWTH MoM DATA")
        print(f"{'='*60}")
        print(f"📁 Input file: {file_path}")
        
        # Determine file type and load data
        file_path = Path(file_path)
        
        if file_path.suffix.lower() in ['.xlsx', '.xls']:
            # Excel file with multiple sheets
            print(f"📊 Loading Excel file with sheets: {sheet1_name}, {sheet2_name}")
            
            # Check file size and basic properties
            file_size = file_path.stat().st_size
            print(f"📁 File size: {file_size:,} bytes")
            
            try:
                # Read first few bytes to detect file format
                with open(file_path, 'rb') as f:
                    header = f.read(8)
                    header_hex = ' '.join(f'{b:02X}' for b in header)
                    print(f"🔍 File header: {header_hex}")
                
                # Determine engine based on actual file format, not just extension
                engine = None
                
                # OLE2 format (Office 97-2003) - starts with D0CF11E0
                if header[:4] == b'\xD0\xCF\x11\xE0':
                    print("📋 Detected: OLE2 format (Excel 97-2003)")
                    try:
                        engine = 'xlrd'
                        test_file = pd.ExcelFile(file_path, engine=engine)
                        print(f"✅ Using engine: {engine}")
                    except Exception as e:
                        print(f"❌ xlrd failed for OLE2 format: {e}")
                        # Try openpyxl as fallback (sometimes works with older files)
                        try:
                            engine = 'openpyxl'
                            test_file = pd.ExcelFile(file_path, engine=engine)
                            print(f"✅ Using fallback engine: {engine}")
                        except Exception as e2:
                            raise Exception(f"Cannot read OLE2 Excel file. xlrd error: {e}, openpyxl error: {e2}")
                
                # ZIP format (Office 2007+) - starts with 504B (PK)
                elif header[:2] == b'PK':
                    print("📋 Detected: ZIP format (Excel 2007+)")
                    try:
                        engine = 'openpyxl'
                        test_file = pd.ExcelFile(file_path, engine=engine)
                        print(f"✅ Using engine: {engine}")
                    except Exception as e:
                        print(f"❌ openpyxl failed: {e}")
                        # Try xlrd as fallback
                        try:
                            engine = 'xlrd'
                            test_file = pd.ExcelFile(file_path, engine=engine)
                            print(f"✅ Using fallback engine: {engine}")
                        except Exception as e2:
                            raise Exception(f"Cannot read ZIP Excel file. openpyxl error: {e}, xlrd error: {e2}")
                
                else:
                    # Fall back to extension-based detection
                    print(f"⚠️  Unknown file format, trying extension-based detection")
                    if file_path.suffix.lower() == '.xlsx':
                        engine = 'openpyxl'
                    else:
                        engine = 'xlrd'
                    
                    test_file = pd.ExcelFile(file_path, engine=engine)
                    print(f"✅ Using engine: {engine}")
                
                # Show available sheets
                available_sheets = test_file.sheet_names
                print(f"📋 Available sheets: {available_sheets}")
                
                # Check if required sheets exist
                if sheet1_name not in available_sheets:
                    print(f"❌ Sheet '{sheet1_name}' not found!")
                    print(f"💡 Try using custom sheet names. Available: {available_sheets}")
                    return None
                if sheet2_name not in available_sheets:
                    print(f"❌ Sheet '{sheet2_name}' not found!")
                    print(f"💡 Try using custom sheet names. Available: {available_sheets}")
                    return None
                
                # Load the data
                print(f"📊 Loading sheet '{sheet1_name}'...")
                df1 = pd.read_excel(file_path, sheet_name=sheet1_name, engine=engine)
                print(f"📊 Loading sheet '{sheet2_name}'...")
                df2 = pd.read_excel(file_path, sheet_name=sheet2_name, engine=engine)
                
            except Exception as e:
                print(f"❌ Error loading Excel file: {e}")
                print(f"💡 This might be due to:")
                print(f"   - Corrupted Excel file")
                print(f"   - Unsupported Excel format")
                print(f"   - File permissions issue")
                print(f"   - Missing required dependencies")
                return None
                
        elif file_path.suffix.lower() == '.csv':
            # Single CSV file (assume it contains both datasets somehow)
            print(f"📊 Loading CSV file: {file_path}")
            df_combined = pd.read_csv(file_path)
            
            # Try to split the data or ask user how to handle
            print(f"⚠️  CSV file detected. Please ensure your CSV has both Export1 and Export2 data.")
            print(f"   For now, treating entire CSV as Export1 and looking for related files...")
            
            # Look for related files
            export2_path = file_path.parent / f"{sheet2_name}.csv"
            if export2_path.exists():
                df1 = df_combined
                df2 = pd.read_csv(export2_path)
                print(f"✅ Found related file: {export2_path}")
            else:
                print(f"❌ Could not find {export2_path}. Please provide Excel file with multiple sheets.")
                return None
        else:
            print(f"❌ Unsupported file type: {file_path.suffix}")
            return None
        
        print(f"📋 Export1 shape: {df1.shape}")
        print(f"📋 Export2 shape: {df2.shape}")
        
        # Validate required columns
        required_cols_df1 = [helper_col, acr_col_export1]
        required_cols_df2 = [helper_col, acr_col_export2]
        
        missing_cols_df1 = [col for col in required_cols_df1 if col not in df1.columns]
        missing_cols_df2 = [col for col in required_cols_df2 if col not in df2.columns]
        
        if missing_cols_df1:
            print(f"❌ Missing columns in Export1: {missing_cols_df1}")
            print(f"   Available columns: {list(df1.columns)}")
            return None
            
        if missing_cols_df2:
            print(f"❌ Missing columns in Export2: {missing_cols_df2}")
            print(f"   Available columns: {list(df2.columns)}")
            return None
        
        print(f"✅ All required columns found")
        
        # Clean and prepare Helper columns for matching
        print(f"🧹 Cleaning Helper columns for matching...")
        df1[helper_col] = df1[helper_col].astype(str).str.strip().str.upper()
        df2[helper_col] = df2[helper_col].astype(str).str.strip().str.upper()
        
        print(f"   Export1 unique Helper values: {df1[helper_col].nunique()}")
        print(f"   Export2 unique Helper values: {df2[helper_col].nunique()}")
        
        # Convert ACR columns to numeric, handling errors
        print(f"🔢 Converting ACR values to numeric...")
        
        # Clean and convert Export1 ACR
        df1[acr_col_export1] = pd.to_numeric(
            df1[acr_col_export1].astype(str).str.replace('[$,]', '', regex=True).str.replace(' ', ''), 
            errors='coerce'
        )
        
        # Clean and convert Export2 ACR  
        df2[acr_col_export2] = pd.to_numeric(
            df2[acr_col_export2].astype(str).str.replace('[$,]', '', regex=True).str.replace(' ', ''), 
            errors='coerce'
        )
        
        # Report conversion issues
        null_count_df1 = df1[acr_col_export1].isnull().sum()
        null_count_df2 = df2[acr_col_export2].isnull().sum()
        
        if null_count_df1 > 0:
            print(f"⚠️  {null_count_df1} ACR values in Export1 could not be converted to numeric")
        if null_count_df2 > 0:
            print(f"⚠️  {null_count_df2} ACR values in Export2 could not be converted to numeric")
        
        # Create lookup dictionary from Export2
        print(f"🔗 Creating lookup mapping from Export2...")
        lookup_dict = dict(zip(df2[helper_col], df2[acr_col_export2]))
        print(f"   Created {len(lookup_dict)} lookup mappings")
        
        # Map ACR values from Export2 to Export1
        print(f"📊 Mapping ACR values from Export2 to Export1...")
        df1['ACR_Export2'] = df1[helper_col].map(lookup_dict)
        
        # Count successful matches
        successful_matches = df1['ACR_Export2'].notna().sum()
        total_records = len(df1)
        match_rate = (successful_matches / total_records) * 100
        
        print(f"   ✅ Successful matches: {successful_matches}/{total_records} ({match_rate:.1f}%)")
        
        # Handle missing matches
        df1['ACR_Export2'] = df1['ACR_Export2'].fillna(0)  # Use 0 instead of "Not Found" for calculations
        
        # Calculate MoM Growth Percentage
        print(f"📈 Calculating MoM Growth percentage...")
        print(f"   Formula: (ACR_Export2 - ACR_Export1) / ACR_Export1 * 100")
        
        # Avoid division by zero
        df1['MoMGrowth'] = np.where(
            (df1[acr_col_export1] != 0) & (df1[acr_col_export1].notna()),
            ((df1['ACR_Export2'] - df1[acr_col_export1]) / df1[acr_col_export1]) * 100,
            np.nan  # Set to NaN where Export1 ACR is 0 or null
        )
        
        # Handle cases where Export1 is 0 but Export2 has value (infinite growth)
        infinite_growth_mask = (df1[acr_col_export1] == 0) & (df1['ACR_Export2'] > 0)
        df1.loc[infinite_growth_mask, 'MoMGrowth'] = 999.99  # Cap at 999.99% for infinite growth
        
        # Handle cases where both are 0 (no growth)
        both_zero_mask = (df1[acr_col_export1] == 0) & (df1['ACR_Export2'] == 0)
        df1.loc[both_zero_mask, 'MoMGrowth'] = 0.0
        
        # Statistics on MoM Growth
        valid_growth = df1['MoMGrowth'].dropna()
        if len(valid_growth) > 0:
            print(f"📊 MoM Growth Statistics:")
            print(f"   Records with valid growth: {len(valid_growth)}")
            print(f"   Average growth: {valid_growth.mean():.2f}%")
            print(f"   Median growth: {valid_growth.median():.2f}%")
            print(f"   Min growth: {valid_growth.min():.2f}%")
            print(f"   Max growth: {valid_growth.max():.2f}%")
            print(f"   Std deviation: {valid_growth.std():.2f}%")
            
            # Count positive vs negative growth
            positive_growth = (valid_growth > 0).sum()
            negative_growth = (valid_growth < 0).sum()
            zero_growth = (valid_growth == 0).sum()
            
            print(f"   Positive growth: {positive_growth} records ({positive_growth/len(valid_growth)*100:.1f}%)")
            print(f"   Negative growth: {negative_growth} records ({negative_growth/len(valid_growth)*100:.1f}%)")
            print(f"   Zero growth: {zero_growth} records ({zero_growth/len(valid_growth)*100:.1f}%)")
        
        # Prepare output filename
        if output_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"ACR_MoM_Growth_{timestamp}.csv"
        
        # Ensure .csv extension
        if not output_filename.endswith('.csv'):
            output_filename += '.csv'
        
        # Save to specific Downloads folder
        downloads_path = Path(r"C:\Users\pramadasan\Downloads\CollaborativeFilter\Reports")
        downloads_path.mkdir(parents=True, exist_ok=True)  # Create directory if it doesn't exist
        output_path = downloads_path / output_filename
        
        # Create the final output with all relevant columns
        output_columns = [helper_col, acr_col_export1, 'ACR_Export2', 'MoMGrowth']
        
        # Add other important columns if they exist
        for col in df1.columns:
            if col not in output_columns and col not in ['ACR_Export2']:  # Avoid duplicates
                output_columns.append(col)
        
        # Select and reorder columns
        final_output_cols = []
        for col in output_columns:
            if col in df1.columns:
                final_output_cols.append(col)
        
        df_output = df1[final_output_cols].copy()
        
        # Save to CSV
        print(f"💾 Saving results to CSV...")
        df_output.to_csv(output_path, index=False)
        
        print(f"✅ ACR MoM Growth processing completed successfully!")
        print(f"   📁 Output file: {output_path}")
        print(f"   📊 Records saved: {len(df_output)}")
        print(f"   🔢 MoMGrowth field ready for collaborative filtering")
        
        # Return the dataframe for collaborative filtering use
        return df_output
        
    except Exception as e:
        print(f"❌ Error processing ACR Growth MoM data: {e}")
        import traceback
        traceback.print_exc()
        return None

def validate_excel_file(file_path):
    """
    Validate if the file is a proper Excel file and detect the actual format
    
    Parameters:
    file_path: Path to the Excel file
    
    Returns:
    tuple: (is_valid, actual_format) where actual_format is 'xlsx', 'xls', or None
    """
    try:
        # Check if file exists
        if not os.path.exists(file_path):
            print(f"❌ File does not exist: {file_path}")
            return False, None
        
        # Check file size
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            print(f"❌ File is empty: {file_path}")
            return False, None
        
        # Check file extension
        file_extension = os.path.splitext(file_path)[1].lower()
        
        # Read first few bytes to check file signature
        with open(file_path, 'rb') as f:
            first_bytes = f.read(8)
        
        # Excel file signatures
        xlsx_signature = b'PK'  # ZIP signature for .xlsx
        xls_signatures = [b'\xD0\xCF\x11\xE0', b'\x09\x08']  # OLE signatures for .xls
        
        # Determine actual file format based on signature
        if first_bytes.startswith(xlsx_signature):
            actual_format = 'xlsx'
            if file_extension != '.xlsx':
                print(f"⚠️  File has .xlsx content but {file_extension} extension")
        elif any(first_bytes.startswith(sig) for sig in xls_signatures):
            actual_format = 'xls'
            if file_extension != '.xls':
                print(f"⚠️  File has .xls content but {file_extension} extension - this is common!")
                print(f"   Will use appropriate engine for .xls format")
        else:
            print(f"❌ Unknown file format")
            print(f"   First bytes: {first_bytes.hex()}")
            print(f"   Expected: PK... for .xlsx or D0CF11E0... for .xls")
            return False, None
        
        print(f"✅ File validation passed: {os.path.basename(file_path)} ({file_size:,} bytes)")
        print(f"   Detected format: {actual_format.upper()}")
        return True, actual_format
        
    except Exception as e:
        print(f"❌ Error validating file: {e}")
        return False, None

# Step 1: Read Excel or CSV file
def read_data_file(file_path):
    """
    Read data from Excel or CSV file based on file extension
    
    Parameters:
    file_path: Path to the data file (Excel or CSV)
    
    Returns:
    DataFrame or None if error
    """
    try:
        # Get file extension
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension in ['.xlsx', '.xls']:
            # First validate the Excel file and detect actual format
            is_valid, actual_format = validate_excel_file(file_path)
            if not is_valid:
                print(f"❌ File validation failed. Please check the file and try again.")
                return None
            
            # Read Excel file using the detected format (not the file extension)
            print(f"🔍 Loading Excel file using {actual_format.upper()} format...")
            
            # Strategy 1: Use appropriate engine based on detected format
            try:
                if actual_format == 'xlsx':
                    data = pd.read_excel(file_path, engine='openpyxl')
                    print(f"✅ Excel file loaded successfully with openpyxl! ({len(data)} rows, {len(data.columns)} columns)")
                else:  # actual_format == 'xls'
                    data = pd.read_excel(file_path, engine='xlrd')
                    print(f"✅ Excel file loaded successfully with xlrd! ({len(data)} rows, {len(data.columns)} columns)")
            except Exception as e1:
                print(f"⚠️  Primary engine failed: {str(e1)[:100]}...")
                
                # Strategy 2: Try alternative engines based on detected format
                engines_to_try = []
                if actual_format == 'xlsx':
                    engines_to_try = ['xlrd', 'calamine']
                else:  # actual_format == 'xls'
                    engines_to_try = ['openpyxl', 'calamine']
                
                data = None
                for engine in engines_to_try:
                    try:
                        print(f"🔄 Trying {engine} engine...")
                        data = pd.read_excel(file_path, engine=engine)
                        print(f"✅ Excel file loaded successfully with {engine}! ({len(data)} rows, {len(data.columns)} columns)")
                        break
                    except Exception as e2:
                        print(f"⚠️  {engine} engine failed: {str(e2)[:60]}...")
                        continue
                
                # Strategy 3: Try without specifying engine (let pandas auto-detect)
                if data is None:
                    try:
                        print(f"🔄 Trying auto-detection...")
                        data = pd.read_excel(file_path)
                        print(f"✅ Excel file loaded successfully with auto-detection! ({len(data)} rows, {len(data.columns)} columns)")
                    except Exception as e3:
                        print(f"⚠️  Auto-detection failed: {str(e3)[:60]}...")
                
                # Strategy 4: Suggest manual conversion
                if data is None:
                    print(f"\n❌ All Excel reading strategies failed!")
                    print(f"💡 SOLUTIONS TO TRY:")
                    print(f"   1. Open the file in Excel and 'Save As' a new .xlsx file")
                    print(f"   2. Export the data as CSV from Excel")
                    print(f"   3. Try using 'Export' instead of 'Save As' in Excel")
                    print(f"   4. Check if the file is password protected")
                    print(f"   5. Verify the file isn't corrupted by opening it in Excel")
                    print(f"\n🔧 Original Error Details:")
                    print(f"   File: {file_path}")
                    print(f"   Extension: {file_extension}")
                    print(f"   Primary Error: {e1}")
                    return None
        elif file_extension == '.csv':
            # Read CSV file with automatic delimiter detection
            try:
                # First try comma delimiter
                data = pd.read_csv(file_path)
                print(f"✅ CSV file loaded successfully! ({len(data)} rows, {len(data.columns)} columns)")
            except Exception:
                # If comma fails, try semicolon delimiter
                try:
                    data = pd.read_csv(file_path, delimiter=';')
                    print(f"✅ CSV file loaded successfully with semicolon delimiter! ({len(data)} rows, {len(data.columns)} columns)")
                except Exception:
                    # If both fail, try tab delimiter
                    data = pd.read_csv(file_path, delimiter='\t')
                    print(f"✅ CSV file loaded successfully with tab delimiter! ({len(data)} rows, {len(data.columns)} columns)")
        else:
            print(f"❌ Unsupported file format: {file_extension}")
            print("Supported formats: .xlsx, .xls, .csv")
            return None
        
        # Display basic file information
        print(f"📊 File info:")
        print(f"   • File type: {file_extension.upper()}")
        print(f"   • Dimensions: {data.shape[0]} rows × {data.shape[1]} columns")
        print(f"   • Memory usage: {data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Show column types
        print(f"   • Column types:")
        for col in data.columns[:10]:  # Show first 10 columns
            dtype = str(data[col].dtype)
            null_count = data[col].isnull().sum()
            print(f"     - {col}: {dtype} ({null_count} nulls)")
        if len(data.columns) > 10:
            print(f"     ... and {len(data.columns) - 10} more columns")
        
        return data
        
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        print(f"   File: {file_path}")
        print(f"   Extension: {file_extension if 'file_extension' in locals() else 'unknown'}")
        return None

# Legacy function for backward compatibility
def read_excel_file(file_path):
    """Legacy function - use read_data_file instead"""
    return read_data_file(file_path)

def create_sample_csv(file_path="sample_collaborative_data.csv"):
    """
    Create a sample CSV file for testing collaborative filtering
    
    Parameters:
    file_path: Path where to save the sample CSV file
    
    Returns:
    Path to created file or None if error
    """
    try:
        # Create sample data
        np.random.seed(42)
        
        # Sample users, items, and interactions
        users = [f"User_{i:03d}" for i in range(1, 101)]  # 100 users
        items = [f"Product_{chr(65 + i//26)}{i%26 + 1}" for i in range(50)]  # 50 products
        
        data_rows = []
        
        # Generate realistic interaction data
        for user in users:
            # Each user interacts with 5-15 random items
            num_interactions = np.random.randint(5, 16)
            user_items = np.random.choice(items, num_interactions, replace=False)
            
            for item in user_items:
                # Generate ratings, purchase amounts, or risk scores
                rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.2, 0.3, 0.3])
                purchase_amount = np.random.uniform(10, 1000)
                risk_score = np.random.choice(['Low', 'Medium', 'High'], p=[0.6, 0.3, 0.1])
                
                data_rows.append({
                    'UserID': user,
                    'ItemID': item,
                    'Rating': rating,
                    'PurchaseAmount': round(purchase_amount, 2),
                    'RiskLevel': risk_score,
                    'InteractionCount': np.random.randint(1, 20),
                    'Category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'])
                })
        
        # Create DataFrame and save as CSV
        df = pd.DataFrame(data_rows)
        df.to_csv(file_path, index=False)
        
        print(f"✅ Sample CSV file created: {file_path}")
        print(f"   • {len(df)} interaction records")
        print(f"   • {len(users)} users, {len(items)} items")
        print(f"   • Columns: {list(df.columns)}")
        
        return file_path
        
    except Exception as e:
        print(f"❌ Error creating sample CSV: {e}")
        return None

# Step 1.5: Filter data to exclude certain values
def filter_data(data, exclusions):
    """
    Filter out rows based on multiple column criteria with AND operations
    
    Parameters:
    data: DataFrame to filter
    exclusions: Dictionary where keys are filter identifiers and values are filter configurations
    
    Returns:
    Filtered DataFrame
    """
    original_rows = len(data)
    filtered_data = data.copy()
    
    print(f"\nApplying {len(exclusions)} filters with AND logic...")
    print("=" * 50)
    
    for i, (key, filter_config) in enumerate(exclusions.items(), 1):
        before_count = len(filtered_data)
        print(f"\nFilter {i}/{len(exclusions)}: ", end="")
        
        if isinstance(filter_config, tuple):
            filter_type = filter_config[0]
            
            if filter_type == "range_filter":
                # Handle numeric range-based filtering
                _, column, range_type, threshold = filter_config
                
                if column in filtered_data.columns:
                    if range_type == "below":
                        filtered_data = filtered_data[filtered_data[column] >= threshold]
                        print(f"Exclude {column} < {threshold}")
                    
                    elif range_type == "above":
                        filtered_data = filtered_data[filtered_data[column] <= threshold]
                        print(f"Exclude {column} > {threshold}")
                    
                    elif range_type == "outside":
                        lower, upper = threshold
                        filtered_data = filtered_data[
                            (filtered_data[column] >= lower) & (filtered_data[column] <= upper)
                        ]
                        print(f"Keep {column} between {lower} and {upper}")
                else:
                    print(f"Column '{column}' not found - SKIPPED")
            
            elif filter_type == "text_pattern":
                # Handle text pattern filtering
                _, column, pattern_type, pattern_text, case_sensitive = filter_config
                
                if column in filtered_data.columns:
                    text_column = filtered_data[column].astype(str)
                    
                    if not case_sensitive:
                        text_column = text_column.str.lower()
                        pattern_text = pattern_text.lower()
                    
                    if pattern_type == "1":  # Contains
                        mask = text_column.str.contains(pattern_text, na=False)
                        filtered_data = filtered_data[~mask]
                        print(f"Exclude {column} containing '{pattern_text}'")
                    
                    elif pattern_type == "2":  # Starts with
                        mask = text_column.str.startswith(pattern_text, na=False)
                        filtered_data = filtered_data[~mask]
                        print(f"Exclude {column} starting with '{pattern_text}'")
                    
                    elif pattern_type == "3":  # Ends with
                        mask = text_column.str.endswith(pattern_text, na=False)
                        filtered_data = filtered_data[~mask]
                        print(f"Exclude {column} ending with '{pattern_text}'")
                    
                    elif pattern_type == "4":  # Exact match
                        mask = text_column == pattern_text
                        filtered_data = filtered_data[~mask]
                        print(f"Exclude {column} exactly matching '{pattern_text}'")
                    
                    elif pattern_type == "5":  # Does not contain
                        mask = ~text_column.str.contains(pattern_text, na=False)
                        filtered_data = filtered_data[~mask]
                        print(f"Exclude {column} not containing '{pattern_text}'")
                else:
                    print(f"Column '{column}' not found - SKIPPED")
            
            elif filter_type == "text_length":
                # Handle text length filtering
                _, column, length_type, threshold = filter_config
                
                if column in filtered_data.columns:
                    text_lengths = filtered_data[column].astype(str).str.len()
                    
                    if length_type == "below":
                        mask = text_lengths >= threshold
                        filtered_data = filtered_data[mask]
                        print(f"Exclude {column} shorter than {threshold} chars")
                    
                    elif length_type == "above":
                        mask = text_lengths <= threshold
                        filtered_data = filtered_data[mask]
                        print(f"Exclude {column} longer than {threshold} chars")
                    
                    elif length_type == "range":
                        min_len, max_len = threshold
                        mask = (text_lengths >= min_len) & (text_lengths <= max_len)
                        filtered_data = filtered_data[mask]
                        print(f"Keep {column} between {min_len}-{max_len} chars")
                else:
                    print(f"Column '{column}' not found - SKIPPED")
            
            elif filter_type == "regex":
                # Handle regex filtering
                _, column, regex_pattern, case_sensitive = filter_config
                
                if column in filtered_data.columns:
                    try:
                        flags = 0 if case_sensitive else re.IGNORECASE
                        text_column = filtered_data[column].astype(str)
                        mask = text_column.str.contains(regex_pattern, regex=True, flags=flags, na=False)
                        filtered_data = filtered_data[~mask]
                        print(f"Exclude {column} matching regex '{regex_pattern}'")
                    except Exception as e:
                        print(f"Regex error on {column}: {e} - SKIPPED")
                else:
                    print(f"Column '{column}' not found - SKIPPED")
            
            elif filter_type == "multiple_values":
                # Handle multiple values filtering (NEW)
                _, column, values_list, exclude_mode = filter_config
                
                if column in filtered_data.columns:
                    if exclude_mode:  # Exclude these values
                        mask = ~filtered_data[column].isin(values_list)
                        filtered_data = filtered_data[mask]
                        print(f"Exclude {column} in {values_list}")
                    else:  # Keep only these values
                        mask = filtered_data[column].isin(values_list)
                        filtered_data = filtered_data[mask]
                        print(f"Keep only {column} in {values_list}")
                else:
                    print(f"Column '{column}' not found - SKIPPED")
        
        else:
            # Handle legacy value-based filtering (for backward compatibility)
            column = key
            values_to_exclude = filter_config
            
            if column in filtered_data.columns:
                mask = ~filtered_data[column].isin(values_to_exclude)
                filtered_data = filtered_data[mask]
                print(f"Exclude {column} in {values_to_exclude}")
            else:
                print(f"Column '{column}' not found - SKIPPED")
        
        # Show progress
        after_count = len(filtered_data)
        removed = before_count - after_count
        if removed > 0:
            print(f"  → Removed {removed:,} rows ({removed/before_count*100:.1f}%)")
        else:
            print(f"  → No rows removed")
        
        # Check if we've filtered out all data
        if after_count == 0:
            print(f"\n⚠️  WARNING: All data filtered out at step {i}!")
            print("Consider relaxing your filters.")
            break
    
    final_rows = len(filtered_data)
    total_removed = original_rows - final_rows
    
    print("\n" + "=" * 50)
    print(f"FILTERING SUMMARY:")
    print(f"Original rows: {original_rows:,}")
    print(f"Final rows: {final_rows:,}")
    print(f"Removed: {total_removed:,} ({total_removed/original_rows*100:.1f}%)")
    print(f"Remaining: {final_rows/original_rows*100:.1f}% of original data")
    
    if final_rows == 0:
        print("\n❌ ERROR: All data was filtered out!")
        print("Suggestions:")
        print("• Review your filter criteria")
        print("• Use less restrictive thresholds")
        print("• Apply filters one at a time to see impact")
        
    elif final_rows < original_rows * 0.1:  # Less than 10% remaining
        print(f"\n⚠️  WARNING: Only {final_rows/original_rows*100:.1f}% of data remains!")
        print("This may impact the quality of collaborative filtering results.")
        
        confirm = input("Continue with this filtered dataset? (y/n): ")
        if confirm.lower() != 'y':
            print("Filtering cancelled. Using original dataset.")
            return data.copy()
    
    return filtered_data

def get_exclusion_filters(data):
    """
    Interactive function to get exclusion filters from user with AND operations
    
    Returns:
    Dictionary of exclusions
    """
    exclusions = {}
    
    print("\n=== ADVANCED DATA FILTERING OPTIONS ===")
    print("This filtering system supports:")
    print("• Multiple columns with AND operations")
    print("• Multiple values per column with OR operations within column")
    print("• Text patterns, ranges, and regex filtering")
    print("")
    print("Do you want to apply filters to your data? (y/n): ", end="")
    if input().lower() != 'y':
        return exclusions
    
    print("\nAvailable columns for filtering:")
    for i, col in enumerate(data.columns):
        dtype = str(data[col].dtype)
        sample_values = data[col].dropna().unique()[:5]  # Show first 5 unique values
        print(f"{i+1}. {col} ({dtype}) - Sample: {list(sample_values)}")
    
    print("\n" + "="*60)
    print("FILTER CONFIGURATION")
    print("="*60)
    print("You can add multiple filters. All filters will be applied with AND logic.")
    print("Within each column, multiple values will be combined with OR logic.")
    
    filter_count = 0
    
    while True:
        print(f"\n--- Filter #{filter_count + 1} ---")
        print("Enter column number to filter (or 'done' to finish, 'summary' to review): ", end="")
        choice = input().strip()
        
        if choice.lower() == 'done':
            break
        elif choice.lower() == 'summary':
            print_filter_summary(exclusions)
            continue
        
        try:
            col_idx = int(choice) - 1
            column_name = data.columns[col_idx]
            col_dtype = str(data[column_name].dtype)
            
            print(f"\nSelected column: '{column_name}' ({col_dtype})")
            
            # Check if column is numeric
            if data[column_name].dtype in ['int64', 'float64', 'int32', 'float32']:
                exclusions = handle_numeric_column_filtering(data, column_name, exclusions, filter_count)
            else:
                exclusions = handle_text_column_filtering(data, column_name, exclusions, filter_count)
            
            filter_count += 1
            
        except (ValueError, IndexError) as e:
            print(f"Invalid input: {e}. Please try again.")
    
    # Show final filter summary
    if exclusions:
        print("\n" + "="*60)
        print("FINAL FILTER SUMMARY")
        print("="*60)
        print_filter_summary(exclusions)
        
        # Ask for confirmation
        confirm = input("\nApply these filters? (y/n): ").lower()
        if confirm != 'y':
            print("Filters cancelled. No filtering will be applied.")
            return {}
    
    return exclusions

def print_filter_summary(exclusions):
    """Print a summary of current filters"""
    if not exclusions:
        print("No filters configured yet.")
        return
    
    print("\nCurrent filters (ALL will be applied with AND logic):")
    for i, (key, filter_config) in enumerate(exclusions.items(), 1):
        if isinstance(filter_config, tuple):
            filter_type = filter_config[0]
            column = filter_config[1] if len(filter_config) > 1 else "Unknown"
            
            if filter_type == "range_filter":
                _, _, range_type, threshold = filter_config
                if range_type == "below":
                    print(f"  {i}. {column}: Exclude values < {threshold}")
                elif range_type == "above":
                    print(f"  {i}. {column}: Exclude values > {threshold}")
                elif range_type == "outside":
                    lower, upper = threshold
                    print(f"  {i}. {column}: Keep only values between {lower} and {upper}")
                    
            elif filter_type == "text_pattern":
                _, _, pattern_type, pattern_text, case_sensitive = filter_config
                sensitivity = "case-sensitive" if case_sensitive else "case-insensitive"
                pattern_names = {"1": "contains", "2": "starts with", "3": "ends with", 
                               "4": "exact match", "5": "does not contain"}
                print(f"  {i}. {column}: Exclude where {pattern_names.get(pattern_type, 'matches')} '{pattern_text}' ({sensitivity})")
                
            elif filter_type == "text_length":
                _, _, length_type, threshold = filter_config
                if length_type == "below":
                    print(f"  {i}. {column}: Exclude text shorter than {threshold} characters")
                elif length_type == "above":
                    print(f"  {i}. {column}: Exclude text longer than {threshold} characters")
                elif length_type == "range":
                    min_len, max_len = threshold
                    print(f"  {i}. {column}: Keep only text between {min_len} and {max_len} characters")
                    
            elif filter_type == "regex":
                _, _, regex_pattern, case_sensitive = filter_config
                sensitivity = "case-sensitive" if case_sensitive else "case-insensitive"
                print(f"  {i}. {column}: Exclude matching regex '{regex_pattern}' ({sensitivity})")
                
            elif filter_type == "multiple_values":
                _, _, values_list, exclude_mode = filter_config
                mode_text = "Exclude" if exclude_mode else "Keep only"
                print(f"  {i}. {column}: {mode_text} values: {values_list}")
        else:
            # Handle legacy format
            values_list = filter_config
            print(f"  {i}. {key}: Exclude values: {values_list}")

def handle_numeric_column_filtering(data, column_name, exclusions, filter_count):
    """Handle filtering for numeric columns"""
    print(f"\nColumn '{column_name}' is numeric.")
    min_val, max_val = data[column_name].min(), data[column_name].max()
    print(f"Value range: {min_val} to {max_val}")
    
    print("\nChoose filtering method:")
    print("1. Exclude specific values (multiple values allowed)")
    print("2. Exclude values below threshold")
    print("3. Exclude values above threshold")
    print("4. Keep only values within range")
    print("5. Skip this column")
    
    method = input("Enter method (1-5): ").strip()
    
    if method == "1":
        unique_values = sorted(data[column_name].unique())
        print(f"\nUnique values in '{column_name}' (first 20):")
        for i, val in enumerate(unique_values[:20]):
            print(f"{i+1}. {val}")
        if len(unique_values) > 20:
            print(f"... and {len(unique_values) - 20} more values")
        
        print(f"\nEnter values to EXCLUDE (comma-separated):")
        print("Example: 1.5, 2.0, 3.7")
        values_input = input("Values: ").strip()
        
        if values_input:
            try:
                values_to_exclude = [float(x.strip()) for x in values_input.split(',')]
                exclusions[f"{column_name}_multiple_{filter_count}"] = (
                    "multiple_values", column_name, values_to_exclude, True  # True = exclude mode
                )
                print(f"Will exclude values: {values_to_exclude}")
            except ValueError:
                print("Invalid numeric values entered.")
    
    elif method == "2":
        threshold = float(input(f"Exclude values below: "))
        exclusions[f"{column_name}_below_{threshold}_{filter_count}"] = (
            "range_filter", column_name, "below", threshold
        )
        print(f"Will exclude values below {threshold}")
    
    elif method == "3":
        threshold = float(input(f"Exclude values above: "))
        exclusions[f"{column_name}_above_{threshold}_{filter_count}"] = (
            "range_filter", column_name, "above", threshold
        )
        print(f"Will exclude values above {threshold}")
    
    elif method == "4":
        lower = float(input(f"Keep values above: "))
        upper = float(input(f"Keep values below: "))
        exclusions[f"{column_name}_range_{lower}_{upper}_{filter_count}"] = (
            "range_filter", column_name, "outside", (lower, upper)
        )
        print(f"Will keep only values between {lower} and {upper}")
    
    elif method == "5":
        print("Skipping this column.")
    
    return exclusions

def handle_text_column_filtering(data, column_name, exclusions, filter_count):
    """Handle filtering for text columns"""
    unique_values = data[column_name].dropna().unique()
    print(f"\nColumn '{column_name}' contains text data.")
    print(f"Total unique values: {len(unique_values)}")
    
    print("\nChoose filtering method:")
    print("1. Exclude specific values (multiple values allowed)")
    print("2. Filter by text patterns")
    print("3. Filter by text length")
    print("4. Regular expression filtering")
    print("5. Skip this column")
    
    method = input("Enter method (1-5): ").strip()
    
    if method == "1":
        print(f"\nUnique values in '{column_name}' (first 20):")
        for i, val in enumerate(unique_values[:20]):
            print(f"{i+1}. {val}")
        if len(unique_values) > 20:
            print(f"... and {len(unique_values) - 20} more values")
        
        print(f"\nEnter values to EXCLUDE (comma-separated):")
        print("You can enter actual values or numbers corresponding to the list above")
        print("Example: Value1, Value2, Value3  OR  1, 5, 12")
        values_input = input("Values: ").strip()
        
        if values_input:
            # Parse the input
            if values_input.replace(',', '').replace(' ', '').isdigit():
                # If input is numeric indices
                indices = [int(x.strip()) - 1 for x in values_input.split(',')]
                values_to_exclude = [unique_values[i] for i in indices if 0 <= i < len(unique_values)]
            else:
                # If input is actual values
                values_to_exclude = [x.strip() for x in values_input.split(',')]
            
            exclusions[f"{column_name}_multiple_{filter_count}"] = (
                "multiple_values", column_name, values_to_exclude, True  # True = exclude mode
            )
            print(f"Will exclude values: {values_to_exclude}")
    
    elif method == "2":
        # Text pattern filtering (existing code)
        exclusions = handle_text_pattern_filtering(data, column_name, exclusions, filter_count)
    
    elif method == "3":
        # Text length filtering (existing code)
        exclusions = handle_text_length_filtering(data, column_name, exclusions, filter_count)
    
    elif method == "4":
        # Regex filtering (existing code)
        exclusions = handle_regex_filtering(data, column_name, exclusions, filter_count)
    
    elif method == "5":
        print("Skipping this column.")
    
    return exclusions

def handle_text_pattern_filtering(data, column_name, exclusions, filter_count):
    """Handle text pattern filtering"""
    print(f"\nText pattern filtering for '{column_name}':")
    print("Choose pattern type:")
    print("1. Contains text")
    print("2. Starts with text")
    print("3. Ends with text")
    print("4. Exact match")
    print("5. Does not contain text")
    
    pattern_type = input("Enter pattern type (1-5): ").strip()
    pattern_text = input("Enter text pattern: ").strip()
    
    if pattern_text:
        case_sensitive = input("Case sensitive? (y/n): ").lower() == 'y'
        
        exclusions[f"{column_name}_pattern_{pattern_type}_{filter_count}"] = (
            "text_pattern", column_name, pattern_type, pattern_text, case_sensitive
        )
        
        pattern_names = {
            "1": "contains", "2": "starts with", "3": "ends with", 
            "4": "exact match", "5": "does not contain"
        }
        sensitivity = "case-sensitive" if case_sensitive else "case-insensitive"
        print(f"Will exclude rows where '{column_name}' {pattern_names.get(pattern_type, 'matches')} '{pattern_text}' ({sensitivity})")
    
    return exclusions

def handle_text_length_filtering(data, column_name, exclusions, filter_count):
    """Handle text length filtering"""
    text_lengths = data[column_name].dropna().astype(str).str.len()
    min_len, max_len = text_lengths.min(), text_lengths.max()
    print(f"\nText length range in '{column_name}': {min_len} to {max_len} characters")
    print("Choose length filter:")
    print("1. Exclude text shorter than X characters")
    print("2. Exclude text longer than X characters")
    print("3. Keep only text within length range")
    
    length_type = input("Enter filter type (1-3): ").strip()
    
    if length_type == "1":
        min_length = int(input("Exclude text shorter than: "))
        exclusions[f"{column_name}_length_below_{min_length}_{filter_count}"] = (
            "text_length", column_name, "below", min_length
        )
        print(f"Will exclude text shorter than {min_length} characters")
    
    elif length_type == "2":
        max_length = int(input("Exclude text longer than: "))
        exclusions[f"{column_name}_length_above_{max_length}_{filter_count}"] = (
            "text_length", column_name, "above", max_length
        )
        print(f"Will exclude text longer than {max_length} characters")
    
    elif length_type == "3":
        min_length = int(input("Minimum length: "))
        max_length = int(input("Maximum length: "))
        exclusions[f"{column_name}_length_range_{min_length}_{max_length}_{filter_count}"] = (
            "text_length", column_name, "range", (min_length, max_length)
        )
        print(f"Will keep only text between {min_length} and {max_length} characters")
    
    return exclusions

def handle_regex_filtering(data, column_name, exclusions, filter_count):
    """Handle regex filtering"""
    print(f"\nRegular expression filtering for '{column_name}':")
    print("Example patterns:")
    print("  ^[A-Z] - starts with capital letter")
    print("  \\d+$ - ends with numbers")
    print("  @.+\\. - contains email-like pattern")
    print("  [Tt]est - contains 'Test' or 'test'")
    
    regex_pattern = input("Enter regex pattern to EXCLUDE: ").strip()
    
    if regex_pattern:
        try:
            # Test the regex pattern
            re.compile(regex_pattern)
            
            case_sensitive = input("Case sensitive? (y/n): ").lower() == 'y'
            
            exclusions[f"{column_name}_regex_{filter_count}"] = (
                "regex", column_name, regex_pattern, case_sensitive
            )
            
            sensitivity = "case-sensitive" if case_sensitive else "case-insensitive"
            print(f"Will exclude rows matching regex pattern '{regex_pattern}' ({sensitivity})")
            
        except re.error as e:
            print(f"Invalid regex pattern: {e}")
    
    return exclusions

# Step 2: Identify users and items
def identify_users_items(data, user_col, item_col, value_col):
    try:
        users = data[user_col].unique()
        items = data[item_col].unique()
        print(f"Identified {len(users)} users and {len(items)} items.")
        return users, items
    except KeyError as e:
        print(f"Error: Column {e} not found in the data.")
        print(f"Available columns: {list(data.columns)}")
        return None, None

# Step 3: Build the interaction matrix
def build_interaction_matrix(data, user_col, item_col, value_col):
    # Check if value column contains text that needs to be converted to numeric
    sample_values = data[value_col].dropna().unique()[:10]
    print(f"Sample values in '{value_col}': {sample_values}")
    
    # Check if values are text-based risk ratings or similar
    if data[value_col].dtype == 'object':  # Text/string column
        print(f"Converting text values in '{value_col}' to numeric...")
        
        # Create a copy to avoid modifying original data
        data_copy = data.copy()
        
        # Common text-to-numeric mappings
        risk_mappings = {
            # Risk ratings
            'Low Risk': 1, 'Low': 1, 'L': 1,
            'Medium Risk': 2, 'Medium': 2, 'M': 2, 'Moderate': 2,
            'High Risk': 3, 'High': 3, 'H': 3,
            'Critical': 4, 'Very High': 4,
            
            # Priority levels
            'Low Priority': 1, 'Normal': 2, 'High Priority': 3, 'Critical Priority': 4,
            
            # Status levels
            'Good': 1, 'Fair': 2, 'Poor': 3, 'Bad': 4,
            
            # Boolean-like
            'No': 0, 'Yes': 1, 'False': 0, 'True': 1,
            
            # Satisfaction levels
            'Very Satisfied': 5, 'Satisfied': 4, 'Neutral': 3, 'Dissatisfied': 2, 'Very Dissatisfied': 1
        }
        
        # Try to map known text values to numbers
        mapped_count = 0
        for text_val, num_val in risk_mappings.items():
            mask = data_copy[value_col].astype(str).str.contains(text_val, case=False, na=False)
            if mask.any():
                data_copy.loc[mask, value_col] = num_val
                mapped_count += mask.sum()
        
        print(f"Mapped {mapped_count} text values to numeric")
        
        # For remaining text values, try to extract numbers or create ordinal mapping
        remaining_text = data_copy[data_copy[value_col].apply(lambda x: not str(x).replace('.', '').replace('-', '').isdigit())]
        
        if len(remaining_text) > 0:
            unique_remaining = remaining_text[value_col].unique()
            print(f"Remaining text values that need mapping: {unique_remaining}")
            
            print("\nChoose how to handle remaining text values:")
            print("1. Create ordinal mapping (assign increasing numbers)")
            print("2. Set all to same value")
            print("3. Remove rows with text values")
            
            choice = input("Enter choice (1-3): ").strip()
            
            if choice == "1":
                # Create ordinal mapping
                unique_values = sorted(unique_remaining)
                ordinal_mapping = {val: idx + 1 for idx, val in enumerate(unique_values)}
                print(f"Ordinal mapping: {ordinal_mapping}")
                
                for text_val, num_val in ordinal_mapping.items():
                    mask = data_copy[value_col] == text_val
                    data_copy.loc[mask, value_col] = num_val
            
            elif choice == "2":
                default_value = float(input("Enter default numeric value: "))
                mask = data_copy[value_col].apply(lambda x: not str(x).replace('.', '').replace('-', '').isdigit())
                data_copy.loc[mask, value_col] = default_value
                print(f"Set {mask.sum()} text values to {default_value}")
            
            elif choice == "3":
                before_count = len(data_copy)
                mask = data_copy[value_col].apply(lambda x: str(x).replace('.', '').replace('-', '').isdigit())
                data_copy = data_copy[mask]
                after_count = len(data_copy)
                print(f"Removed {before_count - after_count} rows with text values")
        
        # Convert to numeric
        try:
            data_copy[value_col] = pd.to_numeric(data_copy[value_col], errors='coerce')
            
            # Handle any NaN values created by conversion
            nan_count = data_copy[value_col].isna().sum()
            if nan_count > 0:
                print(f"Warning: {nan_count} values could not be converted and will be filled with 0")
                data_copy[value_col] = data_copy[value_col].fillna(0)
            
            data = data_copy
            
        except Exception as e:
            print(f"Error converting to numeric: {e}")
            return None
    
    else:
        print(f"'{value_col}' is already numeric")
    
    # Now build the interaction matrix with numeric values
    try:
        interaction_matrix = data.pivot_table(
            index=user_col, 
            columns=item_col, 
            values=value_col, 
            fill_value=0,
            aggfunc='mean'  # Use mean to handle duplicate user-item combinations
        )
        print(f"Interaction matrix created: {interaction_matrix.shape[0]} users × {interaction_matrix.shape[1]} items")
        return interaction_matrix
    except Exception as e:
        print(f"Error creating interaction matrix: {e}")
        return None

# Step 4: Normalize the data
def normalize_matrix(matrix):
    # Check if matrix has any variation
    # Compute means only over observed (non-zero) entries to avoid bias from fill_value=0
    try:
        observed = matrix.replace(0, np.nan)
        user_means = observed.mean(axis=1, skipna=True)

        # If entire row is NaN (no observed interactions), fill mean with 0
        user_means = user_means.fillna(0)

        # If matrix has no variation at all, warn but still return a copy
        if matrix.values.std() == 0:
            print("Warning: All values in the matrix are the same. Normalization may not be meaningful.")

        normalized_matrix = matrix.sub(user_means, axis=0)
        print("Data normalized (mean-centered over observed entries).")
        return normalized_matrix
    except Exception as e:
        print(f"Error normalizing matrix: {e}")
        print("Using original matrix without normalization...")
        return matrix


def compute_row_means_observed(matrix):
    """Compute per-row means using only observed (non-zero) entries.

    Returns a pandas Series indexed by the matrix rows.
    """
    try:
        observed = matrix.replace(0, np.nan)
        row_means = observed.mean(axis=1, skipna=True).fillna(0)
        return row_means
    except Exception as e:
        print(f"Error computing row means: {e}")
        # Fallback: return zeros
        return pd.Series(0, index=matrix.index)


def calculate_confidence_matrix(interaction_matrix, alpha=40):
    """
    Transform interaction matrix to confidence matrix for implicit ALS.
    
    Formula: confidence = 1 + alpha * log(1 + interaction_count)
    This is a standard transformation for implicit feedback data.
    
    Args:
        interaction_matrix: pandas DataFrame with interaction counts
        alpha: confidence scaling parameter (default 40)
    
    Returns:
        pandas DataFrame with confidence scores
    """
    try:
        # Apply confidence transformation: 1 + alpha * log(1 + R)
        confidence_matrix = 1 + alpha * np.log(1 + interaction_matrix)
        
        print(f"✅ Applied confidence weighting with alpha={alpha}")
        print(f"   Original range: [{interaction_matrix.min().min():.3f}, {interaction_matrix.max().max():.3f}]")
        print(f"   Confidence range: [{confidence_matrix.min().min():.3f}, {confidence_matrix.max().max():.3f}]")
        
        return confidence_matrix
        
    except Exception as e:
        print(f"❌ Error applying confidence weighting: {e}")
        return interaction_matrix

# Step 5: Choose a collaborative filtering variant

def user_based_cf(matrix):
    """User-based collaborative filtering using cosine similarity"""
    similarity = cosine_similarity(matrix)
    print("✅ User-based similarity calculated using cosine similarity.")
    return similarity

def item_based_cf(matrix):
    """Item-based collaborative filtering using cosine similarity"""
    similarity = cosine_similarity(matrix.T)
    print("✅ Item-based similarity calculated using cosine similarity.")
    return similarity

def matrix_factorization_svd(matrix, n_components=10):
    """Matrix factorization using Truncated SVD"""
    try:
        # Ensure we don't use more components than the smaller matrix dimension
        max_components = min(matrix.shape) - 1
        n_components = min(n_components, max_components)
        
        if n_components <= 0:
            print("⚠️  Matrix too small for SVD factorization")
            return None, None
        
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_factors = svd.fit_transform(matrix)
        item_factors = svd.components_.T
        
        print(f"✅ Matrix factorization (SVD) completed with {n_components} components.")
        print(f"   User factors shape: {user_factors.shape}")
        print(f"   Item factors shape: {item_factors.shape}")
        
        return user_factors, item_factors
    except Exception as e:
        print(f"❌ SVD factorization error: {e}")
        return None, None

def export_sparse_matrix_to_csv(matrix, filename="sparse_matrix_dump.csv", user_labels=None, item_labels=None):
    """Export sparse matrix data to CSV for detailed inspection"""
    try:
        if hasattr(matrix, 'todense'):
            sparse_matrix = matrix
        else:
            sparse_matrix = sparse.csr_matrix(matrix)
        
        # Convert to COO format for easier iteration
        coo = sparse_matrix.tocoo()
        
        # Prepare data for CSV
        data_rows = []
        
        print(f"🔄 Preparing sparse matrix export...")
        print(f"   Matrix shape: {sparse_matrix.shape}")
        print(f"   Non-zero elements: {sparse_matrix.nnz:,}")
        
        # Create labels if not provided
        if user_labels is None:
            user_labels = [f"user_{i:05d}" for i in range(sparse_matrix.shape[0])]
        if item_labels is None:
            item_labels = [f"item_{i:05d}" for i in range(sparse_matrix.shape[1])]
        
        # Build the data
        for i, (row, col, val) in enumerate(zip(coo.row, coo.col, coo.data)):
            user_id = user_labels[row] if row < len(user_labels) else f"user_{row:05d}"
            item_id = item_labels[col] if col < len(item_labels) else f"item_{col:05d}"
            
            data_rows.append({
                'row_index': row,
                'col_index': col,
                'user_id': user_id,
                'item_id': item_id,
                'rating': val,
                'interaction_type': 'explicit' if val > 0 else 'implicit'
            })
            
            if (i + 1) % 10000 == 0:
                print(f"   Processed {i+1:,} / {sparse_matrix.nnz:,} non-zero elements...")
        
        # Create DataFrame and save
        df = pd.DataFrame(data_rows)
        
        # Add some summary statistics
        summary_stats = {
            'matrix_shape_rows': sparse_matrix.shape[0],
            'matrix_shape_cols': sparse_matrix.shape[1],
            'total_elements': sparse_matrix.shape[0] * sparse_matrix.shape[1],
            'nonzero_elements': sparse_matrix.nnz,
            'sparsity_percent': 100 * (1 - sparse_matrix.nnz / (sparse_matrix.shape[0] * sparse_matrix.shape[1])),
            'min_rating': sparse_matrix.data.min(),
            'max_rating': sparse_matrix.data.max(),
            'mean_rating': sparse_matrix.data.mean(),
            'unique_users': len(set(coo.row)),
            'unique_items': len(set(coo.col))
        }
        
        # Save to CSV
        output_path = os.path.join(os.path.expanduser("~/Downloads"), filename)
        df.to_csv(output_path, index=False)
        
        # Save summary stats to a separate file
        stats_filename = filename.replace('.csv', '_summary.txt')
        stats_path = os.path.join(os.path.expanduser("~/Downloads"), stats_filename)
        
        with open(stats_path, 'w') as f:
            f.write("SPARSE MATRIX SUMMARY STATISTICS\n")
            f.write("=" * 40 + "\n")
            f.write(f"Matrix Shape: {summary_stats['matrix_shape_rows']} × {summary_stats['matrix_shape_cols']}\n")
            f.write(f"Total Elements: {summary_stats['total_elements']:,}\n")
            f.write(f"Non-Zero Elements: {summary_stats['nonzero_elements']:,}\n")
            f.write(f"Sparsity: {summary_stats['sparsity_percent']:.2f}%\n")
            f.write(f"Unique Users: {summary_stats['unique_users']}\n")
            f.write(f"Unique Items: {summary_stats['unique_items']}\n")
            f.write(f"Rating Range: {summary_stats['min_rating']:.3f} to {summary_stats['max_rating']:.3f}\n")
            f.write(f"Mean Rating: {summary_stats['mean_rating']:.3f}\n")
            f.write("\nMATRIX STRUCTURE:\n")
            f.write("- Rows = Users (each row represents a user)\n")
            f.write("- Columns = Items (each column represents an item)\n")
            f.write("- Values = Ratings/Interactions between users and items\n")
        
        print(f"✅ Sparse matrix exported successfully!")
        print(f"   📁 Data file: {output_path}")
        print(f"   📊 Summary file: {stats_path}")
        print(f"   📋 {len(df):,} non-zero interactions saved")
        
        return output_path, stats_path
        
    except Exception as e:
        print(f"❌ Error exporting sparse matrix: {e}")
        return None, None

def dump_sparse_matrix_info(matrix, matrix_name="Matrix"):
    """Dump detailed information about the sparse matrix structure"""
    try:
        print(f"\n{'='*60}")
        print(f"SPARSE MATRIX DUMP: {matrix_name}")
        print(f"{'='*60}")
        
        if hasattr(matrix, 'todense'):
            # It's already a sparse matrix
            sparse_matrix = matrix
        else:
            # Convert to sparse matrix
            sparse_matrix = sparse.csr_matrix(matrix)
        
        print(f"Matrix Type: {type(sparse_matrix)}")
        print(f"Matrix Shape: {sparse_matrix.shape} (rows × columns)")
        print(f"Data Type: {sparse_matrix.dtype}")
        print(f"Total Elements: {sparse_matrix.shape[0] * sparse_matrix.shape[1]:,}")
        print(f"Non-Zero Elements: {sparse_matrix.nnz:,}")
        print(f"Sparsity: {100 * (1 - sparse_matrix.nnz / (sparse_matrix.shape[0] * sparse_matrix.shape[1])):.2f}%")
        print(f"Memory Usage: {sparse_matrix.data.nbytes + sparse_matrix.indices.nbytes + sparse_matrix.indptr.nbytes:,} bytes")
        
        print(f"\n📊 MATRIX STRUCTURE:")
        print(f"   • Rows represent: Users (each row is a user)")
        print(f"   • Columns represent: Items (each column is an item)")
        print(f"   • Values represent: Ratings/Interactions")
        
        # Show sample of non-zero values
        print(f"\n🔍 SAMPLE NON-ZERO VALUES (first 10):")
        if sparse_matrix.nnz > 0:
            coo = sparse_matrix.tocoo()
            sample_size = min(10, sparse_matrix.nnz)
            print(f"   Row   Col   Value    (User_ID → Item_ID: Rating)")
            print(f"   " + "-" * 45)
            for i in range(sample_size):
                row, col, val = coo.row[i], coo.col[i], coo.data[i]
                print(f"   {row:3d}   {col:3d}   {val:6.2f}    (User_{row:03d} → Item_{col:03d}: {val:.2f})")
        
        # Show matrix statistics
        if sparse_matrix.nnz > 0:
            print(f"\n📈 VALUE STATISTICS:")
            print(f"   Min value: {sparse_matrix.data.min():.3f}")
            print(f"   Max value: {sparse_matrix.data.max():.3f}")
            print(f"   Mean value: {sparse_matrix.data.mean():.3f}")
            print(f"   Std deviation: {sparse_matrix.data.std():.3f}")
        
        # Show row/column distribution
        print(f"\n📊 ROW/COLUMN DISTRIBUTION:")
        row_sums = np.array(sparse_matrix.sum(axis=1)).flatten()
        col_sums = np.array(sparse_matrix.sum(axis=0)).flatten()
        
        print(f"   Users with interactions: {np.count_nonzero(row_sums)}/{sparse_matrix.shape[0]} ({100*np.count_nonzero(row_sums)/sparse_matrix.shape[0]:.1f}%)")
        print(f"   Items with interactions: {np.count_nonzero(col_sums)}/{sparse_matrix.shape[1]} ({100*np.count_nonzero(col_sums)/sparse_matrix.shape[1]:.1f}%)")
        print(f"   Avg interactions per user: {row_sums.mean():.2f}")
        print(f"   Avg interactions per item: {col_sums.mean():.2f}")
        
        print(f"{'='*60}")
        
        return sparse_matrix
        
    except Exception as e:
        print(f"❌ Error dumping sparse matrix info: {e}")
        return None

def export_user_item_matrices_csv(method_results, downloads_path):
    """Export complete user-item matrices for all methods as CSV files (like heatmap with values)"""
    try:
        print(f"\n💾 EXPORTING USER-ITEM MATRICES AS CSV...")
        print("="*60)
        
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        exported_files = []
        
        for method_key, result in method_results.items():
            method_name = result['method_name'].replace(' ', '_').replace('-', '_')
            
            # Export Original Interaction Matrix
            if result['interaction_matrix'] is not None:
                try:
                    filename = os.path.join(downloads_path, f"{method_name}_Original_UserItem_Matrix_{timestamp}.csv")
                    interaction_df = pd.DataFrame(
                        result['interaction_matrix'],
                        index=result['actual_users'],
                        columns=result['actual_items']
                    )
                    interaction_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - Original Matrix: {interaction_df.shape[0]} users × {interaction_df.shape[1]} items")
                except Exception as e:
                    print(f"   ❌ {method_name} - Original Matrix export failed: {e}")
                
            # Export Normalized Matrix (if available)
            if result['normalized_matrix'] is not None:
                try:
                    filename = os.path.join(downloads_path, f"{method_name}_Normalized_UserItem_Matrix_{timestamp}.csv")
                    normalized_df = pd.DataFrame(
                        result['normalized_matrix'],
                        index=result['actual_users'],
                        columns=result['actual_items']
                    )
                    normalized_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - Normalized Matrix: {normalized_df.shape[0]} users × {normalized_df.shape[1]} items")
                except Exception as e:
                    print(f"   ❌ {method_name} - Normalized Matrix export failed: {e}")
            
            # Export Reconstructed Matrix (if we have factors from ALS/SVD)
            if result['user_factors'] is not None and result['item_factors'] is not None:
                try:
                    # Reconstruct the matrix from factors
                    reconstructed_matrix = np.dot(result['user_factors'], result['item_factors'].T)
                    
                    # Validate dimensions before creating DataFrame
                    expected_users = len(result['actual_users'])
                    expected_items = len(result['actual_items'])
                    actual_shape = reconstructed_matrix.shape
                    
                    if actual_shape != (expected_users, expected_items):
                        print(f"   ⚠️  {method_name} - Shape mismatch in reconstructed matrix:")
                        print(f"       Expected: ({expected_users}, {expected_items})")
                        print(f"       Got: {actual_shape}")
                        print(f"       Adjusting matrix dimensions...")
                        
                        # Trim or pad matrix to match expected dimensions
                        min_users = min(actual_shape[0], expected_users)
                        min_items = min(actual_shape[1], expected_items)
                        reconstructed_matrix = reconstructed_matrix[:min_users, :min_items]
                        
                        # Update labels to match matrix size
                        actual_users_trimmed = result['actual_users'][:min_users]
                        actual_items_trimmed = result['actual_items'][:min_items]
                    else:
                        actual_users_trimmed = result['actual_users']
                        actual_items_trimmed = result['actual_items']
                    
                    # If normalization was applied earlier, denormalize reconstructed predictions
                    if result.get('user_means') is not None:
                        try:
                            # Align user means to the reconstructed matrix rows
                            user_means_series = result['user_means']
                            # If we trimmed users, trim means as well
                            user_means_vals = np.array(user_means_series[:len(reconstructed_matrix)])
                            reconstructed_matrix = reconstructed_matrix + user_means_vals.reshape(-1, 1)
                            print(f"   ℹ️  Denormalized reconstructed matrix using stored user means for {method_name}")
                        except Exception as e:
                            print(f"   ⚠️  Could not denormalize reconstructed matrix: {e}")

                    filename = os.path.join(downloads_path, f"{method_name}_Reconstructed_UserItem_Matrix_{timestamp}.csv")
                    reconstructed_df = pd.DataFrame(
                        reconstructed_matrix,
                        index=actual_users_trimmed,
                        columns=actual_items_trimmed
                    )
                    reconstructed_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - Reconstructed Matrix: {reconstructed_df.shape[0]} users × {reconstructed_df.shape[1]} items")
                except Exception as e:
                    print(f"   ❌ {method_name} - Could not reconstruct matrix: {e}")
        
        # Export User Similarity Matrix (for user-based methods)
        for method_key, result in method_results.items():
            method_name = result['method_name'].replace(' ', '_').replace('-', '_')
            
            if result['user_similarity'] is not None:
                try:
                    # Validate user similarity matrix dimensions
                    user_sim_matrix = result['user_similarity']
                    expected_users = len(result['actual_users'])
                    actual_shape = user_sim_matrix.shape
                    
                    if actual_shape[0] != expected_users or actual_shape[1] != expected_users:
                        print(f"   ⚠️  {method_name} - User similarity matrix shape mismatch:")
                        print(f"       Expected: ({expected_users}, {expected_users})")
                        print(f"       Got: {actual_shape}")
                        print(f"       Adjusting matrix dimensions...")
                        
                        # Take the smaller dimension to avoid index errors
                        min_dim = min(actual_shape[0], actual_shape[1], expected_users)
                        user_sim_matrix = user_sim_matrix[:min_dim, :min_dim]
                        actual_users_trimmed = result['actual_users'][:min_dim]
                    else:
                        actual_users_trimmed = result['actual_users']
                    
                    filename = os.path.join(downloads_path, f"{method_name}_User_Similarity_Matrix_{timestamp}.csv")
                    user_sim_df = pd.DataFrame(
                        user_sim_matrix,
                        index=actual_users_trimmed,
                        columns=actual_users_trimmed
                    )
                    user_sim_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - User Similarity Matrix: {user_sim_df.shape[0]} × {user_sim_df.shape[1]}")
                except Exception as e:
                    print(f"   ❌ {method_name} - User Similarity Matrix export failed: {e}")
            
            # Export Item Similarity Matrix (for item-based methods)
            if result['item_similarity'] is not None:
                try:
                    # Validate item similarity matrix dimensions
                    item_sim_matrix = result['item_similarity']
                    expected_items = len(result['actual_items'])
                    actual_shape = item_sim_matrix.shape
                    
                    if actual_shape[0] != expected_items or actual_shape[1] != expected_items:
                        print(f"   ⚠️  {method_name} - Item similarity matrix shape mismatch:")
                        print(f"       Expected: ({expected_items}, {expected_items})")
                        print(f"       Got: {actual_shape}")
                        print(f"       Adjusting matrix dimensions...")
                        
                        # Take the smaller dimension to avoid index errors
                        min_dim = min(actual_shape[0], actual_shape[1], expected_items)
                        item_sim_matrix = item_sim_matrix[:min_dim, :min_dim]
                        actual_items_trimmed = result['actual_items'][:min_dim]
                    else:
                        actual_items_trimmed = result['actual_items']
                    
                    filename = os.path.join(downloads_path, f"{method_name}_Item_Similarity_Matrix_{timestamp}.csv")
                    item_sim_df = pd.DataFrame(
                        item_sim_matrix,
                        index=actual_items_trimmed,
                        columns=actual_items_trimmed
                    )
                    item_sim_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - Item Similarity Matrix: {item_sim_df.shape[0]} × {item_sim_df.shape[1]}")
                except Exception as e:
                    print(f"   ❌ {method_name} - Item Similarity Matrix export failed: {e}")

        # Export PREDICTED Similarity Matrices (for ALS/SVD methods) - NEW
        for method_key, result in method_results.items():
            method_name = result['method_name'].replace(' ', '_').replace('-', '_')
            
            # Export Predicted User Similarity Matrix
            if result.get('predicted_user_similarity') is not None:
                try:
                    predicted_user_sim_matrix = result['predicted_user_similarity']
                    expected_users = len(result['actual_users'])
                    actual_shape = predicted_user_sim_matrix.shape
                    
                    if actual_shape[0] != expected_users or actual_shape[1] != expected_users:
                        print(f"   ⚠️  {method_name} - Predicted user similarity matrix shape mismatch:")
                        print(f"       Expected: ({expected_users}, {expected_users})")
                        print(f"       Got: {actual_shape}")
                        print(f"       Adjusting matrix dimensions...")
                        
                        min_dim = min(actual_shape[0], actual_shape[1], expected_users)
                        predicted_user_sim_matrix = predicted_user_sim_matrix[:min_dim, :min_dim]
                        actual_users_trimmed = result['actual_users'][:min_dim]
                    else:
                        actual_users_trimmed = result['actual_users']
                    
                    filename = os.path.join(downloads_path, f"Predicted_{method_name}_User_Similarity_Matrix_{timestamp}.csv")
                    predicted_user_sim_df = pd.DataFrame(
                        predicted_user_sim_matrix,
                        index=actual_users_trimmed,
                        columns=actual_users_trimmed
                    )
                    predicted_user_sim_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - Predicted User Similarity Matrix: {predicted_user_sim_df.shape[0]} × {predicted_user_sim_df.shape[1]}")
                except Exception as e:
                    print(f"   ❌ {method_name} - Predicted User Similarity Matrix export failed: {e}")
            
            # Export Predicted Item Similarity Matrix
            if result.get('predicted_item_similarity') is not None:
                try:
                    predicted_item_sim_matrix = result['predicted_item_similarity']
                    expected_items = len(result['actual_items'])
                    actual_shape = predicted_item_sim_matrix.shape
                    
                    if actual_shape[0] != expected_items or actual_shape[1] != expected_items:
                        print(f"   ⚠️  {method_name} - Predicted item similarity matrix shape mismatch:")
                        print(f"       Expected: ({expected_items}, {expected_items})")
                        print(f"       Got: {actual_shape}")
                        print(f"       Adjusting matrix dimensions...")
                        
                        min_dim = min(actual_shape[0], actual_shape[1], expected_items)
                        predicted_item_sim_matrix = predicted_item_sim_matrix[:min_dim, :min_dim]
                        actual_items_trimmed = result['actual_items'][:min_dim]
                    else:
                        actual_items_trimmed = result['actual_items']
                    
                    filename = os.path.join(downloads_path, f"Predicted_{method_name}_Item_Similarity_Matrix_{timestamp}.csv")
                    predicted_item_sim_df = pd.DataFrame(
                        predicted_item_sim_matrix,
                        index=actual_items_trimmed,
                        columns=actual_items_trimmed
                    )
                    predicted_item_sim_df.to_csv(filename)
                    exported_files.append(filename)
                    print(f"   ✅ {method_name} - Predicted Item Similarity Matrix: {predicted_item_sim_df.shape[0]} × {predicted_item_sim_df.shape[1]}")
                except Exception as e:
                    print(f"   ❌ {method_name} - Predicted Item Similarity Matrix export failed: {e}")
        
        print(f"\n📊 MATRIX EXPORT SUMMARY:")
        print(f"   • Total matrices exported: {len(exported_files)}")
        print(f"   • Export location: {downloads_path}")
        print(f"   • Files can be opened in Excel, Google Sheets, or any CSV viewer")
        print(f"   • Matrix format: Rows=Users, Columns=Items, Values=Ratings/Similarities")
        
        return exported_files
        
    except Exception as e:
        print(f"❌ Error exporting user-item matrices: {e}")
        import traceback
        traceback.print_exc()
        return []

def generate_matrix_documentation_csv(method_results, exported_files, downloads_path):
    """
    Generate a comprehensive CSV file that explains what each exported matrix file contains,
    how values are calculated, and what they represent.
    """
    try:
        print(f"\n📚 GENERATING MATRIX DOCUMENTATION...")
        
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        doc_filename = os.path.join(downloads_path, f"Matrix_Documentation_Guide_{timestamp}.csv")
        
        # Create documentation entries
        documentation_data = []
        
        # Header information
        documentation_data.append({
            'File_Category': 'OVERVIEW',
            'File_Name_Pattern': 'Collaborative_Filtering_Matrix_Export',
            'Matrix_Type': 'Documentation Guide',
            'Description': 'This file explains all exported matrix files and their values',
            'Value_Calculation': 'N/A - Documentation only',
            'Value_Interpretation': 'Reference guide for understanding all matrix exports',
            'Example_Value': 'N/A',
            'Business_Use_Case': 'Understanding and interpreting collaborative filtering results',
            'Technical_Details': 'Generated automatically with each matrix export',
            'Data_Source': 'System documentation'
        })
        
        documentation_data.append({
            'File_Category': '═══════════════════════════════════════════════════════════',
            'File_Name_Pattern': '═══════════════════════════════════════════════════════════',
            'Matrix_Type': '═══════════════════════════════════════════════════════════',
            'Description': '═══════════════════════════════════════════════════════════',
            'Value_Calculation': '═══════════════════════════════════════════════════════════',
            'Value_Interpretation': '═══════════════════════════════════════════════════════════',
            'Example_Value': '═══════════════════════════════════════════════════════════',
            'Business_Use_Case': '═══════════════════════════════════════════════════════════',
            'Technical_Details': '═══════════════════════════════════════════════════════════',
            'Data_Source': '═══════════════════════════════════════════════════════════'
        })
        
        # Get sample statistics from the first method result
        sample_stats = {}
        if method_results:
            first_method = list(method_results.values())[0]
            if first_method.get('normalized_matrix') is not None:
                norm_matrix = first_method['normalized_matrix']
                try:
                    # Handle both numpy arrays and pandas Series/DataFrames
                    if hasattr(norm_matrix, 'values'):
                        # For pandas DataFrame/Series
                        values = norm_matrix.values
                    else:
                        # For numpy arrays
                        values = norm_matrix
                    
                    sample_stats = {
                        'norm_min': f"{float(values.min()):.1f}",
                        'norm_max': f"{float(values.max()):.1f}",
                        'norm_mean': f"{float(values.mean()):.3f}",
                        'norm_std': f"{float(values.std()):.1f}"
                    }
                except Exception as e:
                    # Fallback values if statistics calculation fails
                    sample_stats = {
                        'norm_min': 'varies',
                        'norm_max': 'varies', 
                        'norm_mean': 'varies',
                        'norm_std': 'varies'
                    }
        
        # Original Interaction Matrix
        documentation_data.append({
            'File_Category': 'INTERACTION_MATRIX',
            'File_Name_Pattern': '*_Original_UserItem_Matrix_*.csv',
            'Matrix_Type': 'Original User-Item Interactions',
            'Description': 'Raw user-item interaction data in matrix format (rows=users, columns=items)',
            'Value_Calculation': 'Direct values from your original dataset (no processing applied)',
            'Value_Interpretation': 'Original ratings, spending amounts, or interaction values as provided in source data',
            'Example_Value': 'If user spent $4500 on Azure Storage, cell shows: 4500',
            'Business_Use_Case': 'Understanding actual user behavior and spending patterns before any ML processing',
            'Technical_Details': 'Pandas DataFrame conversion from raw data with users as index, items as columns',
            'Data_Source': 'Your original input data file (Excel/CSV)'
        })
        
        # Normalized Matrix
        documentation_data.append({
            'File_Category': 'NORMALIZED_MATRIX',
            'File_Name_Pattern': '*_Normalized_UserItem_Matrix_*.csv',
            'Matrix_Type': 'User-Based Mean Centered Values',
            'Description': 'Values showing deviation from each users personal average (center-scaled data)',
            'Value_Calculation': 'Normalized_Value = Original_Value - User_Average_Value (per user row-wise subtraction)',
            'Value_Interpretation': 'Positive = Above user average, Negative = Below user average, Zero = At user average',
            'Example_Value': f"User avg=$7250, Item=$4500 → Normalized=-$2750 (below their average). Range: {sample_stats.get('norm_min', 'varies')} to {sample_stats.get('norm_max', 'varies')}",
            'Business_Use_Case': 'Identify items users prefer/avoid relative to their personal spending patterns',
            'Technical_Details': 'matrix.sub(matrix.mean(axis=1), axis=0) - removes user bias for fair comparison',
            'Data_Source': 'Calculated from Original Interaction Matrix'
        })
        
        # Reconstructed Matrix
        documentation_data.append({
            'File_Category': 'RECONSTRUCTED_MATRIX',
            'File_Name_Pattern': '*_Reconstructed_UserItem_Matrix_*.csv',
            'Matrix_Type': 'ML-Predicted User-Item Values',
            'Description': 'AI-predicted values for ALL user-item pairs (including items users never tried)',
            'Value_Calculation': 'Matrix_Multiplication: np.dot(user_factors, item_factors.T) from ALS/SVD factorization',
            'Value_Interpretation': 'Predicted deviation from user average. Higher values = stronger recommendations',
            'Example_Value': f"+$2900 = Predicted to spend $2900 more than user's typical amount. Range: {sample_stats.get('norm_min', 'varies')} to {sample_stats.get('norm_max', 'varies')}",
            'Business_Use_Case': 'Generate recommendations: highest values per user are top recommendations',
            'Technical_Details': 'Result of matrix factorization - captures latent user preferences and item characteristics',
            'Data_Source': 'Calculated from ALS/SVD machine learning factorization of normalized matrix'
        })
        
        # User Similarity Matrix
        documentation_data.append({
            'File_Category': 'USER_SIMILARITY',
            'File_Name_Pattern': '*_User_Similarity_Matrix_*.csv',
            'Matrix_Type': 'User-to-User Similarity Scores',
            'Description': 'Similarity scores between users based on their rating/spending patterns (symmetric matrix)',
            'Value_Calculation': 'Cosine_Similarity(user_vectors) - measures angle between user preference vectors',
            'Value_Interpretation': '1.0=Identical preferences, 0.0=No similarity, -1.0=Opposite preferences. Typically 0.0-1.0',
            'Example_Value': '0.85 = Users have very similar preferences (85% similarity)',
            'Business_Use_Case': 'Find similar users for targeted marketing, customer segmentation, peer recommendations',
            'Technical_Details': 'sklearn.metrics.pairwise.cosine_similarity applied to user factors or normalized matrix',
            'Data_Source': 'Calculated from user preference vectors (factors from ALS/SVD or normalized rows)'
        })
        
        # Item Similarity Matrix
        documentation_data.append({
            'File_Category': 'ITEM_SIMILARITY',
            'File_Name_Pattern': '*_Item_Similarity_Matrix_*.csv',
            'Matrix_Type': 'Item-to-Item Similarity Scores',
            'Description': 'Similarity scores between items based on how users rate/purchase them (symmetric matrix)',
            'Value_Calculation': 'Cosine_Similarity(item_vectors) - measures how similarly users interact with different items',
            'Value_Interpretation': '1.0=Items used identically by users, 0.0=No pattern, closer to 1.0=good bundle candidates',
            'Example_Value': '0.78 = Items are frequently liked/purchased together (78% similarity)',
            'Business_Use_Case': 'Product bundling, cross-selling, "customers who bought X also bought Y" recommendations',
            'Technical_Details': 'sklearn.metrics.pairwise.cosine_similarity applied to item factors or normalized columns',
            'Data_Source': 'Calculated from item characteristic vectors (factors from ALS/SVD or normalized columns)'
        })
        
        documentation_data.append({
            'File_Category': '═══════════════════════════════════════════════════════════',
            'File_Name_Pattern': '═══════════════════════════════════════════════════════════',
            'Matrix_Type': '═══════════════════════════════════════════════════════════',
            'Description': '═══════════════════════════════════════════════════════════',
            'Value_Calculation': '═══════════════════════════════════════════════════════════',
            'Value_Interpretation': '═══════════════════════════════════════════════════════════',
            'Example_Value': '═══════════════════════════════════════════════════════════',
            'Business_Use_Case': '═══════════════════════════════════════════════════════════',
            'Technical_Details': '═══════════════════════════════════════════════════════════',
            'Data_Source': '═══════════════════════════════════════════════════════════'
        })
        
        # User/Item Pairs Tables (All Pairs, Top 100, Bottom 100)
        documentation_data.append({
            'File_Category': 'SIMILARITY_PAIRS',
            'File_Name_Pattern': '*_All_Pairs.csv, *_Top_100.csv, *_Bottom_100.csv',
            'Matrix_Type': 'Pairwise Similarity Tables',
            'Description': 'User-User or Item-Item similarity pairs in ranked table format for easy analysis',
            'Value_Calculation': 'Extracted from similarity matrices, converted to pair format, ranked by similarity score',
            'Value_Interpretation': 'Each row shows two entities and their similarity score with business categories',
            'Example_Value': 'NETAPP, Microsoft, 0.892, Very High → These users have very similar preferences',
            'Business_Use_Case': 'Quick identification of top similar users/items, Excel-friendly format for business analysis',
            'Technical_Details': 'Upper triangle extraction from similarity matrices to avoid duplicates, with ranking',
            'Data_Source': 'Processed from User/Item Similarity Matrices'
        })
        
        # Summary Reports
        documentation_data.append({
            'File_Category': 'SUMMARY_REPORTS',
            'File_Name_Pattern': 'Comprehensive_Report_*.csv, *.xlsx',
            'Matrix_Type': 'Business-Friendly Summary Tables',
            'Description': 'Executive summary reports with top similarities, recommendations, and business insights',
            'Value_Calculation': 'Aggregated from similarity matrices with business categorization and ranking',
            'Value_Interpretation': 'Pre-analyzed results with categories like "Excellent Match", "Strong Match", business recommendations',
            'Example_Value': 'User1, User2, 0.95, Excellent Match, Highly Recommended for bundling/cross-sell',
            'Business_Use_Case': 'Executive reporting, strategy planning, quick business decision support',
            'Technical_Details': 'Top N filtering, categorical analysis, Excel formatting with multiple sheets',
            'Data_Source': 'Aggregated and analyzed from all matrix types'
        })
        
        documentation_data.append({
            'File_Category': '═══════════════════════════════════════════════════════════',
            'File_Name_Pattern': '═══════════════════════════════════════════════════════════',
            'Matrix_Type': '═══════════════════════════════════════════════════════════',
            'Description': '═══════════════════════════════════════════════════════════',
            'Value_Calculation': '═══════════════════════════════════════════════════════════',
            'Value_Interpretation': '═══════════════════════════════════════════════════════════',
            'Example_Value': '═══════════════════════════════════════════════════════════',
            'Business_Use_Case': '═══════════════════════════════════════════════════════════',
            'Technical_Details': '═══════════════════════════════════════════════════════════',
            'Data_Source': '═══════════════════════════════════════════════════════════'
        })
        
        # Key Formulas and Algorithms
        documentation_data.append({
            'File_Category': 'KEY_FORMULAS',
            'File_Name_Pattern': 'Reference Information',
            'Matrix_Type': 'Mathematical Formulas Used',
            'Description': 'Core mathematical formulas and algorithms used in collaborative filtering',
            'Value_Calculation': 'Normalization: X_norm = X - mean(X_user_row); Cosine: cos(A,B) = A·B/(||A||×||B||); ALS: minimize ||R - UV^T||²',
            'Value_Interpretation': 'Normalization centers data; Cosine measures similarity; ALS finds latent factors',
            'Example_Value': 'Original=$4500, User_avg=$7250 → Normalized=-$2750',
            'Business_Use_Case': 'Understanding the mathematical foundation of recommendations for technical stakeholders',
            'Technical_Details': 'User-based mean centering, cosine similarity calculation, alternating least squares factorization',
            'Data_Source': 'Mathematical algorithms implemented in the system'
        })
        
        # Value Interpretation Guide
        documentation_data.append({
            'File_Category': 'INTERPRETATION_GUIDE',
            'File_Name_Pattern': 'How to Read the Numbers',
            'Matrix_Type': 'Value Interpretation Rules',
            'Description': 'Guidelines for interpreting different types of values in the exported matrices',
            'Value_Calculation': 'Context-dependent based on matrix type and original data scale',
            'Value_Interpretation': 'Similarity: >0.8=Very High, 0.6-0.8=High; Normalized: Positive=Above avg, Negative=Below avg',
            'Example_Value': 'Similarity 0.92=Excellent match; Normalized +$2000=Much above user average',
            'Business_Use_Case': 'Training team members to interpret and act on collaborative filtering results',
            'Technical_Details': 'Threshold-based categorization system with business-friendly labels',
            'Data_Source': 'Statistical analysis of value distributions and business logic'
        })
        
        # Create DataFrame and export
        doc_df = pd.DataFrame(documentation_data)
        doc_df.to_csv(doc_filename, index=False)
        
        print(f"   ✅ Matrix documentation generated: {os.path.basename(doc_filename)}")
        print(f"   📍 Location: {doc_filename}")
        print(f"   📊 Contains explanations for {len([f for f in exported_files])} exported matrix files")
        
        return doc_filename
        
    except Exception as e:
        print(f"❌ Error generating matrix documentation: {e}")
        import traceback
        traceback.print_exc()
        return None

def investigate_als_user_item_dropping():
    """
    Investigates why ALS might be dropping users or items
    """
    print(f"\n🔍 INVESTIGATING ALS USER/ITEM DROPPING")
    print("="*60)
    
    print("Common reasons why ALS drops users/items:")
    print("1. 📊 SPARSITY FILTERING:")
    print("   • ALS may drop users/items with too few interactions")
    print("   • Default minimum interactions threshold might be applied")
    print("   • Very sparse rows/columns might be filtered out")
    
    print("\n2. 🧮 NUMERICAL STABILITY:")
    print("   • Users/items with all-zero interactions")
    print("   • Identical rating patterns across all items/users")
    print("   • Numerical precision issues during factorization")
    
    print("\n3. ⚙️ IMPLICIT LIBRARY BEHAVIOR:")
    print("   • The 'implicit' library may have internal filtering")
    print("   • Model.fit() might apply automatic data cleaning")
    print("   • Sparse matrix conversion might drop empty rows/columns")
    
    print("\n4. 🔄 MATRIX TRANSPOSITION ISSUE:")
    print("   • ALS expects item×user matrix (transposed)")
    print("   • User and item factor dimensions might be swapped")
    print("   • Matrix indexing might not preserve original labels")
    
    print("\n💡 RECOMMENDED SOLUTIONS:")
    print("1. Check for empty rows/columns before ALS")
    print("2. Preserve original user/item labels during factorization") 
    print("3. Use dense matrix reconstruction to maintain dimensions")
    print("4. Add minimum interaction threshold controls")
    
    return True

def diagnose_matrix_shapes(method_results):
    """
    Enhanced diagnostic function to check matrix shapes and identify potential issues
    """
    print(f"\n🔍 MATRIX SHAPE DIAGNOSTICS")
    print("="*60)
    
    # First run the investigation
    investigate_als_user_item_dropping()
    
    for method_key, result in method_results.items():
        method_name = result['method_name']
        print(f"\n📊 {method_name}:")
        
        # Check labels
        num_users = len(result['actual_users']) if result['actual_users'] else 0
        num_items = len(result['actual_items']) if result['actual_items'] else 0
        print(f"   Labels: {num_users} users, {num_items} items")
        
        # Check original data dimensions
        if result['interaction_matrix'] is not None:
            shape = result['interaction_matrix'].shape
            print(f"   ✅ Interaction Matrix: {shape} (Original)")
            if shape != (num_users, num_items):
                print(f"      ⚠️  LABEL MISMATCH: Expected ({num_users}, {num_items})")
        
        if result['normalized_matrix'] is not None:
            shape = result['normalized_matrix'].shape
            print(f"   ✅ Normalized Matrix: {shape}")
            if shape != (num_users, num_items):
                print(f"      ⚠️  LABEL MISMATCH: Expected ({num_users}, {num_items})")
        
        # Check ALS factor dimensions
        if result['user_factors'] is not None:
            shape = result['user_factors'].shape
            expected_users = result['interaction_matrix'].shape[0] if result['interaction_matrix'] is not None else num_users
            print(f"   🔍 User Factors: {shape} (Expected: ({expected_users}, {shape[1]}))")
            if shape[0] != expected_users:
                dropped_users = expected_users - shape[0]
                print(f"      🚨 USERS DROPPED: {dropped_users} users lost in ALS factorization!")
                print(f"         Original users: {expected_users}")
                print(f"         Remaining users: {shape[0]}")
                print(f"         Drop rate: {100*dropped_users/expected_users:.1f}%")
        
        if result['item_factors'] is not None:
            shape = result['item_factors'].shape
            expected_items = result['interaction_matrix'].shape[1] if result['interaction_matrix'] is not None else num_items
            print(f"   🔍 Item Factors: {shape} (Expected: ({expected_items}, {shape[1]}))")
            if shape[0] != expected_items:
                dropped_items = expected_items - shape[0]
                print(f"      🚨 ITEMS DROPPED: {dropped_items} items lost in ALS factorization!")
                print(f"         Original items: {expected_items}")
                print(f"         Remaining items: {shape[0]}")
                print(f"         Drop rate: {100*dropped_items/expected_items:.1f}%")
        
        # Check similarity matrices
        if result['user_similarity'] is not None:
            shape = result['user_similarity'].shape
            print(f"   📊 User Similarity: {shape}")
            expected_shape = result['user_factors'].shape[0] if result['user_factors'] is not None else num_users
            if shape[0] != expected_shape:
                print(f"      ⚠️  DIMENSION MISMATCH: Expected ({expected_shape}, {expected_shape})")
        
        if result['item_similarity'] is not None:
            shape = result['item_similarity'].shape
            print(f"   📊 Item Similarity: {shape}")
            expected_shape = result['item_factors'].shape[0] if result['item_factors'] is not None else num_items
            if shape[0] != expected_shape:
                print(f"      ⚠️  DIMENSION MISMATCH: Expected ({expected_shape}, {expected_shape})")
    
    print(f"\n💡 DIAGNOSIS SUMMARY:")
    print("="*60)
    print("If you see 'USERS DROPPED' or 'ITEMS DROPPED' above,")
    print("this explains why the reconstructed matrix has fewer users/items.")
    print("The ALS algorithm is internally filtering out users/items,")
    print("likely due to sparsity or numerical stability reasons.")
    print(f"\n{'='*60}")

def analyze_reconstructed_matrix_values(method_results):
    """
    Analyze the value ranges and distributions in reconstructed matrices
    """
    print(f"\n📊 RECONSTRUCTED MATRIX VALUE ANALYSIS")
    print("="*70)
    
    for method_key, result in method_results.items():
        method_name = result['method_name']
        
        # Check if we have factors to reconstruct matrix
        if result['user_factors'] is not None and result['item_factors'] is not None:
            print(f"\n🔄 {method_name}:")
            
            try:
                # Reconstruct the matrix
                reconstructed_matrix = np.dot(result['user_factors'], result['item_factors'].T)
                
                # Calculate statistics
                min_val = np.min(reconstructed_matrix)
                max_val = np.max(reconstructed_matrix)
                mean_val = np.mean(reconstructed_matrix)
                std_val = np.std(reconstructed_matrix)
                median_val = np.median(reconstructed_matrix)
                
                print(f"   📈 Value Statistics:")
                print(f"      Range: {min_val:.3f} to {max_val:.3f}")
                print(f"      Mean: {mean_val:.3f}")
                print(f"      Median: {median_val:.3f}")
                print(f"      Std Dev: {std_val:.3f}")
                
                # Value distribution analysis
                very_high = np.sum(reconstructed_matrix >= 2.0)
                high = np.sum((reconstructed_matrix >= 1.0) & (reconstructed_matrix < 2.0))
                above_avg = np.sum((reconstructed_matrix >= 0.5) & (reconstructed_matrix < 1.0))
                neutral = np.sum((reconstructed_matrix >= -0.5) & (reconstructed_matrix < 0.5))
                below_avg = np.sum((reconstructed_matrix >= -1.0) & (reconstructed_matrix < -0.5))
                poor = np.sum(reconstructed_matrix < -1.0)
                
                total_values = reconstructed_matrix.size
                
                print(f"   🎯 Value Distribution:")
                print(f"      🔥 Very High (≥2.0):     {very_high:6,} ({100*very_high/total_values:5.1f}%)")
                print(f"      ⭐ High (1.0-1.9):       {high:6,} ({100*high/total_values:5.1f}%)")  
                print(f"      👍 Above Avg (0.5-0.9):  {above_avg:6,} ({100*above_avg/total_values:5.1f}%)")
                print(f"      🤷 Neutral (-0.5-0.5):   {neutral:6,} ({100*neutral/total_values:5.1f}%)")
                print(f"      👎 Below Avg (-1.0--0.5): {below_avg:6,} ({100*below_avg/total_values:5.1f}%)")
                print(f"      ❌ Poor (<-1.0):         {poor:6,} ({100*poor/total_values:5.1f}%)")
                
                # Recommendation thresholds
                print(f"   💡 Recommendation Interpretation:")
                print(f"      • Values ≥ 1.5: STRONG recommendations")
                print(f"      • Values ≥ 1.0: Good recommendations") 
                print(f"      • Values ≥ 0.5: Moderate recommendations")
                print(f"      • Values < 0: NOT recommended")
                
                # Top and bottom values for context
                flat_matrix = reconstructed_matrix.flatten()
                top_5_idx = np.argpartition(flat_matrix, -5)[-5:]
                bottom_5_idx = np.argpartition(flat_matrix, 5)[:5]
                
                print(f"   🔝 Top 5 Values: {sorted(flat_matrix[top_5_idx], reverse=True)}")
                print(f"   🔻 Bottom 5 Values: {sorted(flat_matrix[bottom_5_idx])}")
                
            except Exception as e:
                print(f"   ❌ Error analyzing {method_name}: {e}")
    
    print(f"\n💡 KEY INSIGHT: These values represent 'how much above/below user's personal average'")
    print(f"   A value of +1.5 means 'predicted to rate 1.5 points above their typical rating'")
    print(f"{'='*70}")

def display_normalized_values_sample(method_results, sample_size=5):
    """
    Display sample normalized values for each method to help understand the data
    """
    print(f"\n📊 NORMALIZED VALUES SAMPLE (First {sample_size} users/items)")
    print("="*80)
    
    for method_key, result in method_results.items():
        method_name = result['method_name']
        
        if result['normalized_matrix'] is not None:
            print(f"\n🔄 {method_name}:")
            
            try:
                normalized_matrix = result['normalized_matrix']
                actual_users = result['actual_users']
                actual_items = result['actual_items']
                
                # Create DataFrame for better display
                norm_df = pd.DataFrame(
                    normalized_matrix,
                    index=actual_users,
                    columns=actual_items
                )
                
                # Show sample of first few users and items
                sample_users = min(sample_size, len(actual_users))
                sample_items = min(sample_size, len(actual_items))
                
                sample_df = norm_df.iloc[:sample_users, :sample_items]
                
                print(f"   📋 Sample Normalized Values:")
                print(f"   {'User':<15}", end="")
                for item in sample_df.columns:
                    print(f"{str(item)[:12]:>15}", end="")
                print()
                print(f"   {'-'*15}", end="")
                for _ in sample_df.columns:
                    print(f"{'-'*15:>15}", end="")
                print()
                
                for user in sample_df.index:
                    print(f"   {str(user)[:14]:<15}", end="")
                    for item in sample_df.columns:
                        value = sample_df.loc[user, item]
                        if pd.notna(value):
                            print(f"{value:>14.1f}", end=" ")
                        else:
                            print(f"{'N/A':>14}", end=" ")
                    print()
                
                # Show statistics
                print(f"\n   📈 Normalized Matrix Statistics:")
                print(f"      Range: {normalized_matrix.min():.1f} to {normalized_matrix.max():.1f}")
                print(f"      Mean: {normalized_matrix.mean():.3f}")
                print(f"      Std Dev: {normalized_matrix.std():.3f}")
                
                # Show user averages (should be close to 0 after normalization)
                user_means = normalized_matrix.mean(axis=1)
                print(f"      User means after normalization: {user_means[:3].round(3).tolist()}... (should be ~0)")
                
            except Exception as e:
                print(f"   ❌ Error displaying normalized values for {method_name}: {e}")
    
    print(f"\n💡 INTERPRETATION:")
    print(f"   • Positive values = User rates this item ABOVE their personal average")
    print(f"   • Negative values = User rates this item BELOW their personal average") 
    print(f"   • Zero values = User rates this item AT their personal average")
    print(f"   • Large positive values = Strong preference for this user")
    print(f"{'='*80}")

def preprocess_matrix_prevent_drops(matrix, min_user_interactions=2, min_item_interactions=2, fill_strategy='mean'):
    """
    Comprehensive preprocessing to prevent ALS from dropping users/items
    
    Args:
        matrix: Input user-item interaction matrix
        min_user_interactions: Minimum interactions required per user
        min_item_interactions: Minimum interactions required per item
        fill_strategy: Strategy for filling sparse data ('mean', 'median', 'zero', 'global_mean')
    
    Returns:
        Preprocessed matrix, preprocessing report
    """
    print(f"\n🔧 PREPROCESSING MATRIX TO PREVENT ALS DROPS")
    print("="*60)
    
    original_shape = matrix.shape
    print(f"📊 Original Matrix: {original_shape[0]} users × {original_shape[1]} items")
    
    # Create a copy to avoid modifying original
    processed_matrix = matrix.copy()
    preprocessing_report = {
        'original_users': original_shape[0],
        'original_items': original_shape[1],
        'removed_users': 0,
        'removed_items': 0,
        'filled_values': 0,
        'final_users': 0,
        'final_items': 0,
        'preprocessing_steps': []
    }
    
    # Step 1: Remove completely empty users/items
    print(f"\n🗑️  STEP 1: Removing Empty Users/Items")
    
    # Find empty rows (users with no interactions)
    empty_users = (processed_matrix == 0).all(axis=1)
    empty_user_count = empty_users.sum()
    
    # Find empty columns (items with no interactions)  
    empty_items = (processed_matrix == 0).all(axis=0)
    empty_item_count = empty_items.sum()
    
    print(f"   Found {empty_user_count} empty users, {empty_item_count} empty items")
    
    if empty_user_count > 0:
        processed_matrix = processed_matrix[~empty_users]
        preprocessing_report['removed_users'] += empty_user_count
        preprocessing_report['preprocessing_steps'].append(f"Removed {empty_user_count} empty users")
        print(f"   ✅ Removed {empty_user_count} empty users")
    
    if empty_item_count > 0:
        processed_matrix = processed_matrix.loc[:, ~empty_items]
        preprocessing_report['removed_items'] += empty_item_count
        preprocessing_report['preprocessing_steps'].append(f"Removed {empty_item_count} empty items")
        print(f"   ✅ Removed {empty_item_count} empty items")
    
    # Step 2: Apply minimum interaction thresholds
    print(f"\n📊 STEP 2: Applying Minimum Interaction Thresholds")
    print(f"   Minimum user interactions: {min_user_interactions}")
    print(f"   Minimum item interactions: {min_item_interactions}")
    
    # Remove users with insufficient interactions
    user_interaction_counts = (processed_matrix != 0).sum(axis=1)
    insufficient_users = user_interaction_counts < min_user_interactions
    insufficient_user_count = insufficient_users.sum()
    
    if insufficient_user_count > 0:
        print(f"   Found {insufficient_user_count} users with <{min_user_interactions} interactions")
        processed_matrix = processed_matrix[~insufficient_users]
        preprocessing_report['removed_users'] += insufficient_user_count
        preprocessing_report['preprocessing_steps'].append(f"Removed {insufficient_user_count} users with <{min_user_interactions} interactions")
        print(f"   ✅ Removed {insufficient_user_count} sparse users")
    
    # Remove items with insufficient interactions
    item_interaction_counts = (processed_matrix != 0).sum(axis=0)
    insufficient_items = item_interaction_counts < min_item_interactions
    insufficient_item_count = insufficient_items.sum()
    
    if insufficient_item_count > 0:
        print(f"   Found {insufficient_item_count} items with <{min_item_interactions} interactions")
        processed_matrix = processed_matrix.loc[:, ~insufficient_items]
        preprocessing_report['removed_items'] += insufficient_item_count
        preprocessing_report['preprocessing_steps'].append(f"Removed {insufficient_item_count} items with <{min_item_interactions} interactions")
        print(f"   ✅ Removed {insufficient_item_count} sparse items")
    
    # Step 3: Fill sparse data
    print(f"\n🎯 STEP 3: Filling Sparse Data (Strategy: {fill_strategy})")
    
    zero_count_before = (processed_matrix == 0).sum().sum()
    
    if fill_strategy == 'mean':
        # Fill with user means for each user
        user_means = processed_matrix.replace(0, np.nan).mean(axis=1)
        for idx, user_mean in user_means.items():
            if not np.isnan(user_mean):
                user_row = processed_matrix.loc[idx]
                processed_matrix.loc[idx] = user_row.replace(0, user_mean)
        
    elif fill_strategy == 'median':
        # Fill with user medians
        user_medians = processed_matrix.replace(0, np.nan).median(axis=1)
        for idx, user_median in user_medians.items():
            if not np.isnan(user_median):
                user_row = processed_matrix.loc[idx]
                processed_matrix.loc[idx] = user_row.replace(0, user_median)
    
    elif fill_strategy == 'global_mean':
        # Fill with global mean of all non-zero values
        global_mean = processed_matrix[processed_matrix != 0].mean().mean()
        processed_matrix = processed_matrix.replace(0, global_mean)
    
    elif fill_strategy == 'zero':
        # Keep zeros as is (no filling)
        pass
    
    else:
        print(f"   ⚠️  Unknown fill strategy '{fill_strategy}', keeping zeros")
    
    zero_count_after = (processed_matrix == 0).sum().sum()
    filled_values = zero_count_before - zero_count_after
    preprocessing_report['filled_values'] = filled_values
    
    if filled_values > 0:
        preprocessing_report['preprocessing_steps'].append(f"Filled {filled_values} sparse values using {fill_strategy} strategy")
        print(f"   ✅ Filled {filled_values} sparse values using {fill_strategy} strategy")
    else:
        print(f"   📊 No values filled (strategy: {fill_strategy})")
    
    # Step 4: Final validation
    final_shape = processed_matrix.shape
    preprocessing_report['final_users'] = final_shape[0]
    preprocessing_report['final_items'] = final_shape[1]
    
    print(f"\n✅ PREPROCESSING COMPLETE")
    print(f"   Original: {original_shape[0]} users × {original_shape[1]} items")
    print(f"   Final: {final_shape[0]} users × {final_shape[1]} items")
    print(f"   Removed: {preprocessing_report['removed_users']} users, {preprocessing_report['removed_items']} items")
    print(f"   Retained: {100*final_shape[0]/original_shape[0]:.1f}% users, {100*final_shape[1]/original_shape[1]:.1f}% items")
    
    if filled_values > 0:
        sparsity_before = 100 * zero_count_before / (original_shape[0] * original_shape[1])
        sparsity_after = 100 * zero_count_after / (final_shape[0] * final_shape[1])
        print(f"   Sparsity: {sparsity_before:.1f}% → {sparsity_after:.1f}%")
    
    return processed_matrix, preprocessing_report

def get_preprocessing_configuration():
    """
    Interactive configuration for matrix preprocessing
    """
    print(f"\n⚙️  MATRIX PREPROCESSING CONFIGURATION")
    print("="*50)
    print("Configure preprocessing to prevent ALS from dropping users/items:")
    
    # Minimum interaction thresholds
    print(f"\n1️⃣  MINIMUM INTERACTION THRESHOLDS")
    print("   Remove users/items with too few interactions")
    
    try:
        min_user_interactions = int(input("   Minimum interactions per user (default: 2): ").strip() or "2")
        min_item_interactions = int(input("   Minimum interactions per item (default: 2): ").strip() or "2")
    except ValueError:
        print("   Using default values: 2 interactions minimum")
        min_user_interactions = 2
        min_item_interactions = 2
    
    # Fill strategy
    print(f"\n2️⃣  SPARSE DATA FILLING STRATEGY")
    print("   Choose how to fill zero/missing values:")
    print("   1. User Mean (fill with each user's average rating)")
    print("   2. User Median (fill with each user's median rating)")  
    print("   3. Global Mean (fill with overall average rating)")
    print("   4. Keep Zeros (no filling)")
    
    fill_choice = input("   Enter choice (1-4, default: 1): ").strip() or "1"
    
    fill_strategy_map = {
        "1": "mean",
        "2": "median", 
        "3": "global_mean",
        "4": "zero"
    }
    
    fill_strategy = fill_strategy_map.get(fill_choice, "mean")
    
    # Apply preprocessing option
    print(f"\n3️⃣  PREPROCESSING APPLICATION")
    apply_preprocessing = input("   Apply preprocessing? (y/n, default: y): ").strip().lower()
    apply_preprocessing = apply_preprocessing != 'n'
    
    config = {
        'apply_preprocessing': apply_preprocessing,
        'min_user_interactions': min_user_interactions,
        'min_item_interactions': min_item_interactions,
        'fill_strategy': fill_strategy
    }
    
    print(f"\n✅ PREPROCESSING CONFIGURATION:")
    print(f"   Apply preprocessing: {apply_preprocessing}")
    if apply_preprocessing:
        print(f"   Min user interactions: {min_user_interactions}")
        print(f"   Min item interactions: {min_item_interactions}")
        print(f"   Fill strategy: {fill_strategy}")
    
    return config

def alternative_factorization_methods(matrix, method='nmf', **kwargs):
    """
    Alternative factorization methods that handle sparse data better
    """
    print(f"\n🔧 ALTERNATIVE FACTORIZATION: {method.upper()}")
    print("="*50)
    
    try:
        if method == 'nmf':
            # Non-negative Matrix Factorization
            from sklearn.decomposition import NMF
            
            n_components = kwargs.get('n_components', 10)
            model = NMF(n_components=n_components, random_state=42, max_iter=200)
            
            # NMF requires non-negative values
            matrix_nonneg = np.maximum(matrix.values, 0)
            
            user_factors = model.fit_transform(matrix_nonneg)
            item_factors = model.components_.T
            
            print(f"   ✅ NMF completed: {user_factors.shape} user factors, {item_factors.shape} item factors")
            
        elif method == 'svd':
            # Truncated SVD (handles sparse data better than full SVD)
            from sklearn.decomposition import TruncatedSVD
            
            n_components = kwargs.get('n_components', 10)
            model = TruncatedSVD(n_components=n_components, random_state=42)
            
            user_factors = model.fit_transform(matrix.values)
            item_factors = model.components_.T
            
            print(f"   ✅ Truncated SVD completed: {user_factors.shape} user factors, {item_factors.shape} item factors")
        
        elif method == 'sparse_pca':
            # Sparse Principal Component Analysis
            from sklearn.decomposition import SparsePCA
            
            n_components = kwargs.get('n_components', 10)
            model = SparsePCA(n_components=n_components, random_state=42, max_iter=10)
            
            user_factors = model.fit_transform(matrix.values)
            # For PCA, we reconstruct item factors
            item_factors = model.components_.T
            
            print(f"   ✅ Sparse PCA completed: {user_factors.shape} user factors, {item_factors.shape} item factors")
        
        else:
            print(f"   ❌ Unknown method: {method}")
            return None, None, None, None
        
        # Calculate similarities
        user_similarity = cosine_similarity(user_factors)
        item_similarity = cosine_similarity(item_factors)
        
        return user_similarity, item_similarity, user_factors, item_factors
        
    except Exception as e:
        print(f"   ❌ {method.upper()} factorization error: {e}")
        return None, None, None, None

def check_matrix_sparsity_issues(matrix, matrix_name="Matrix"):
    """
    Check for sparsity issues that might cause ALS to drop users/items
    """
    print(f"\n🔍 SPARSITY ANALYSIS: {matrix_name}")
    print("="*50)
    
    # Check for completely empty rows (users with no ratings)
    empty_rows = (matrix == 0).all(axis=1)
    empty_row_count = empty_rows.sum()
    
    # Check for completely empty columns (items with no ratings)
    empty_cols = (matrix == 0).all(axis=0)
    empty_col_count = empty_cols.sum()
    
    # Check for rows/columns with very few non-zero values
    row_nonzero_counts = (matrix != 0).sum(axis=1)
    col_nonzero_counts = (matrix != 0).sum(axis=0)
    
    print(f"📊 EMPTY ROWS/COLUMNS:")
    print(f"   Empty rows (users): {empty_row_count}/{matrix.shape[0]} ({100*empty_row_count/matrix.shape[0]:.1f}%)")
    print(f"   Empty columns (items): {empty_col_count}/{matrix.shape[1]} ({100*empty_col_count/matrix.shape[1]:.1f}%)")
    
    print(f"\n📊 SPARSE ROWS/COLUMNS:")
    sparse_threshold = 2  # Less than 2 interactions
    sparse_rows = (row_nonzero_counts < sparse_threshold).sum()
    sparse_cols = (col_nonzero_counts < sparse_threshold).sum()
    
    print(f"   Sparse rows (<{sparse_threshold} interactions): {sparse_rows}/{matrix.shape[0]} ({100*sparse_rows/matrix.shape[0]:.1f}%)")
    print(f"   Sparse columns (<{sparse_threshold} interactions): {sparse_cols}/{matrix.shape[1]} ({100*sparse_cols/matrix.shape[1]:.1f}%)")
    
    # Show distribution of interactions per user/item
    print(f"\n📊 INTERACTION DISTRIBUTION:")
    print(f"   User interactions - Min: {row_nonzero_counts.min()}, Max: {row_nonzero_counts.max()}, Mean: {row_nonzero_counts.mean():.1f}")
    print(f"   Item interactions - Min: {col_nonzero_counts.min()}, Max: {col_nonzero_counts.max()}, Mean: {col_nonzero_counts.mean():.1f}")
    
    # Potential drops
    potential_user_drops = empty_row_count + sparse_rows
    potential_item_drops = empty_col_count + sparse_cols
    
    print(f"\n⚠️  POTENTIAL ALS DROPS:")
    print(f"   Users at risk: {potential_user_drops}/{matrix.shape[0]} ({100*potential_user_drops/matrix.shape[0]:.1f}%)")
    print(f"   Items at risk: {potential_item_drops}/{matrix.shape[1]} ({100*potential_item_drops/matrix.shape[1]:.1f}%)")
    
    if potential_user_drops > 0 or potential_item_drops > 0:
        print(f"\n💡 RECOMMENDATION:")
        print("   Consider preprocessing to remove empty/sparse users/items")
        print("   or use a different factorization method that handles sparse data better.")
    
    return {
        'empty_rows': empty_row_count,
        'empty_cols': empty_col_count,
        'sparse_rows': sparse_rows,
        'sparse_cols': sparse_cols,
        'potential_user_drops': potential_user_drops,
        'potential_item_drops': potential_item_drops
    }

def verify_matrix_dimension_consistency(method_results):
    """
    Verify that normalized and reconstructed matrices have consistent dimensions
    """
    print(f"\n✅ MATRIX DIMENSION CONSISTENCY VERIFICATION")
    print("="*60)
    
    for method_key, result in method_results.items():
        method_name = result['method_name']
        print(f"\n📊 {method_name}:")
        
        # Get matrix dimensions
        interaction_shape = result['interaction_matrix'].shape if result['interaction_matrix'] is not None else None
        normalized_shape = result['normalized_matrix'].shape if result['normalized_matrix'] is not None else None
        
        print(f"   Interaction Matrix: {interaction_shape}")
        print(f"   Normalized Matrix: {normalized_shape}")
        
        # Check factor matrices (for factorization methods)
        if result.get('user_factors') is not None:
            user_factors_shape = result['user_factors'].shape
            print(f"   User Factors: {user_factors_shape}")
            
            if interaction_shape and user_factors_shape[0] == interaction_shape[0]:
                print(f"   ✅ User dimensions consistent: {user_factors_shape[0]} users match")
            else:
                print(f"   ⚠️  User dimensions inconsistent")
        
        if result.get('item_factors') is not None:
            item_factors_shape = result['item_factors'].shape
            print(f"   Item Factors: {item_factors_shape}")
            
            if interaction_shape and item_factors_shape[0] == interaction_shape[1]:
                print(f"   ✅ Item dimensions consistent: {item_factors_shape[0]} items match")
            else:
                print(f"   ⚠️  Item dimensions inconsistent")
        
        # Overall consistency check
        if interaction_shape and normalized_shape and interaction_shape == normalized_shape:
            print(f"   ✅ PERFECT CONSISTENCY: All matrices have identical dimensions")
            
            # If this is ALS, verify reconstructed matrix will have same dimensions
            if method_key == 'matrix_factorization_als' and result.get('user_factors') is not None and result.get('item_factors') is not None:
                user_factors_shape = result['user_factors'].shape
                item_factors_shape = result['item_factors'].shape
                
                reconstructed_shape = (user_factors_shape[0], item_factors_shape[0])
                if reconstructed_shape == interaction_shape:
                    print(f"   🎯 RECONSTRUCTED MATRIX WILL BE: {reconstructed_shape} (matches normalized matrix)")
                else:
                    print(f"   ⚠️  RECONSTRUCTED MATRIX WILL BE: {reconstructed_shape} (doesn't match)")
        else:
            print(f"   ❌ INCONSISTENT DIMENSIONS")
    
    print(f"\n{'='*60}")

def ensure_matrix_dimension_consistency(interaction_matrix, normalized_matrix, method_key):
    """
    Ensure that both normalized and reconstructed matrices have the same dimensions
    by applying consistent preprocessing to both
    """
    print(f"\n🔧 ENSURING MATRIX DIMENSION CONSISTENCY")
    print("="*60)
    
    original_shape = interaction_matrix.shape
    print(f"📊 Original dimensions: {original_shape[0]} users × {original_shape[1]} items")
    
    # Create consistent copies
    consistent_interaction = interaction_matrix.copy()
    consistent_normalized = normalized_matrix.copy()
    
    # Step 1: Remove completely empty users/items from BOTH matrices
    print(f"\n�️  STEP 1: Removing empty users/items from both matrices")
    
    # Find empty rows (users) in the interaction matrix
    empty_users = (consistent_interaction == 0).all(axis=1)
    empty_user_count = empty_users.sum()
    
    # Find empty columns (items) in the interaction matrix  
    empty_items = (consistent_interaction == 0).all(axis=0)
    empty_item_count = empty_items.sum()
    
    print(f"   Found {empty_user_count} empty users, {empty_item_count} empty items")
    
    # Remove from both matrices consistently
    if empty_user_count > 0:
        consistent_interaction = consistent_interaction[~empty_users]
        consistent_normalized = consistent_normalized[~empty_users]
        print(f"   ✅ Removed {empty_user_count} empty users from both matrices")
    
    if empty_item_count > 0:
        consistent_interaction = consistent_interaction.loc[:, ~empty_items]
        consistent_normalized = consistent_normalized.loc[:, ~empty_items]
        print(f"   ✅ Removed {empty_item_count} empty items from both matrices")
    
    # Step 2: Apply minimum interaction thresholds to BOTH matrices
    print(f"\n📊 STEP 2: Applying consistent interaction thresholds")
    
    min_interactions = 1  # Very lenient to preserve as much data as possible
    
    # Remove users with insufficient interactions
    user_interaction_counts = (consistent_interaction != 0).sum(axis=1)
    insufficient_users = user_interaction_counts < min_interactions
    insufficient_user_count = insufficient_users.sum()
    
    if insufficient_user_count > 0:
        consistent_interaction = consistent_interaction[~insufficient_users]
        consistent_normalized = consistent_normalized[~insufficient_users]
        print(f"   ✅ Removed {insufficient_user_count} sparse users from both matrices")
    
    # Remove items with insufficient interactions
    item_interaction_counts = (consistent_interaction != 0).sum(axis=0)
    insufficient_items = item_interaction_counts < min_interactions
    insufficient_item_count = insufficient_items.sum()
    
    if insufficient_item_count > 0:
        consistent_interaction = consistent_interaction.loc[:, ~insufficient_items]
        consistent_normalized = consistent_normalized.loc[:, ~insufficient_items]
        print(f"   ✅ Removed {insufficient_item_count} sparse items from both matrices")
    
    final_shape = consistent_interaction.shape
    
    print(f"\n✅ CONSISTENT DIMENSIONS ACHIEVED")
    print(f"   Original: {original_shape[0]} users × {original_shape[1]} items")
    print(f"   Consistent: {final_shape[0]} users × {final_shape[1]} items")
    print(f"   Both normalized and reconstructed matrices will have identical dimensions")
    
    # Verify dimensions match
    assert consistent_interaction.shape == consistent_normalized.shape, \
        f"Dimension mismatch: {consistent_interaction.shape} vs {consistent_normalized.shape}"
    
    return consistent_interaction, consistent_normalized

def matrix_factorization_als(matrix, factors=10, iterations=20, regularization=0.1, enable_preprocessing=True, original_matrix=None, use_confidence=False, alpha=40):
    """Matrix factorization using Alternating Least Squares (ALS) with dimension consistency"""
    try:
        print(f"🔄 Starting ALS matrix factorization with dimension consistency...")
        print(f"   Factors: {factors}, Iterations: {iterations}, Regularization: {regularization}")
        print(f"   Confidence weighting: {'Enabled' if use_confidence else 'Disabled'}")
        if use_confidence:
            print(f"   Alpha parameter: {alpha}")
        
        # Show original matrix dimensions before any processing
        print(f"\n📊 MATRIX DIMENSIONS:")
        print(f"   Input matrix shape: {matrix.shape} (users × items)")
        print(f"   Users: {matrix.shape[0]}")
        print(f"   Items: {matrix.shape[1]}")
        print(f"   Non-zero values: {(matrix != 0).sum().sum()}")
        print(f"   Sparsity: {100 * (1 - (matrix != 0).sum().sum() / (matrix.shape[0] * matrix.shape[1])):.2f}%")
        
        # Apply confidence weighting if requested
        processed_matrix = matrix
        if use_confidence:
            processed_matrix = calculate_confidence_matrix(matrix, alpha=alpha)
        
        # Convert to sparse matrix for ALS
        sparse_matrix = sparse.csr_matrix(processed_matrix)
        
        print(f"\n📊 SPARSE MATRIX FOR ALS:")
        print(f"   Matrix shape: {sparse_matrix.shape} (users × items)")
        print(f"   Non-zero elements: {sparse_matrix.nnz}")
        
        # Initialize ALS model
        model = AlternatingLeastSquares(
            factors=factors,
            iterations=iterations,
            regularization=regularization,
            random_state=42,
            use_native=True,
            use_cg=True
        )
        
        print(f"\n🔄 FITTING ALS MODEL...")
        print(f"   Input to ALS: {sparse_matrix.T.shape} (transposed: items × users)")
        
        # Fit the model
        model.fit(sparse_matrix.T)  # ALS expects item-user matrix
        
        # Extract factor matrices
        user_factors = model.user_factors
        item_factors = model.item_factors
        
        print(f"\n📊 ALS OUTPUT DIMENSIONS:")
        print(f"   User factors shape: {user_factors.shape}")
        print(f"   Item factors shape: {item_factors.shape}")
        print(f"   Expected user factors: ({processed_matrix.shape[0]}, {factors})")
        print(f"   Expected item factors: ({processed_matrix.shape[1]}, {factors})")
        
        # With proper preprocessing, dimensions should match exactly
        if user_factors.shape[0] == processed_matrix.shape[0] and item_factors.shape[0] == processed_matrix.shape[1]:
            print(f"   ✅ PERFECT DIMENSION MATCH!")
            print(f"   ✅ No padding required - preprocessing worked correctly")
        else:
            print(f"   ⚠️  Dimension mismatch detected:")
            print(f"   Expected users: {processed_matrix.shape[0]}, Got: {user_factors.shape[0]}")
            print(f"   Expected items: {processed_matrix.shape[1]}, Got: {item_factors.shape[0]}")
            print(f"   This suggests the preprocessing step may need adjustment.")
        
        print(f"✅ ALS matrix factorization completed!")
        
        # Calculate similarities from the factorized matrices
        user_similarity = cosine_similarity(user_factors)
        item_similarity = cosine_similarity(item_factors)
        
        print(f"\n📊 FINAL SIMILARITY MATRIX DIMENSIONS:")
        print(f"   User similarity shape: {user_similarity.shape}")
        print(f"   Item similarity shape: {item_similarity.shape}")
        
        return user_similarity, item_similarity, user_factors, item_factors
        
    except Exception as e:
        print(f"❌ ALS factorization error: {e}")
        import traceback
        print("Full error trace:")
        traceback.print_exc()
        return None, None, None, None

def select_collaborative_filtering_methods():
    """Allow user to select which collaborative filtering methods to use with preprocessing options"""
    print("\n" + "="*60)
    print("🎯 SELECT COLLABORATIVE FILTERING METHODS")
    print("="*60)
    
    available_methods = {
        'user_based': {
            'name': 'User-Based Collaborative Filtering',
            'description': 'Find similar users based on rating patterns. Good for recommendation systems.',
            'key': 'user_based',
            'preprocessing': False  # User-based doesn't need special preprocessing
        },
        'item_based': {
            'name': 'Item-Based Collaborative Filtering', 
            'description': 'Find similar items based on user ratings. Good for "customers who bought X also bought Y".',
            'key': 'item_based',
            'preprocessing': False  # Item-based doesn't need special preprocessing
        },
        'matrix_factorization_svd': {
            'name': 'Matrix Factorization (SVD)',
            'description': 'Dimensionality reduction using Singular Value Decomposition. Handles sparse data well.',
            'key': 'matrix_factorization_svd',
            'preprocessing': False  # SVD handles sparse data naturally
        },
        'matrix_factorization_als': {
            'name': 'Matrix Factorization (ALS)',
            'description': 'Alternating Least Squares factorization with preprocessing to prevent user/item dropping.',
            'key': 'matrix_factorization_als',
            'preprocessing': True  # ALS benefits from preprocessing
        }
    }
    
    print("Available collaborative filtering methods:")
    print()
    
    for i, (key, info) in enumerate(available_methods.items(), 1):
        print(f"{i}. {info['name']}")
        print(f"   📝 {info['description']}")
        if info['preprocessing']:
            print(f"   🔧 Includes automatic preprocessing to prevent user/item dropping")
        print()
    
    print("Selection options:")
    print("• Enter numbers separated by commas (e.g., '1,3,4' for multiple methods)")
    print("• Enter 'all' to select all methods")
    print("• Press Enter for default (ALS with preprocessing)")
    
    while True:
        selection = input("Enter your selection: ").strip().lower()
        
        if selection == '' or selection == 'default':
            # Default to ALS with preprocessing
            selected_methods = {
                'matrix_factorization_als': available_methods['matrix_factorization_als']
            }
            print("✅ Using default: Matrix Factorization (ALS) with preprocessing")
            break
            
        elif selection == 'all':
            selected_methods = available_methods.copy()
            print("✅ Selected all methods")
            break
            
        else:
            try:
                # Parse comma-separated numbers
                indices = [int(x.strip()) for x in selection.split(',')]
                
                # Validate indices
                valid_indices = []
                method_keys = list(available_methods.keys())
                
                for idx in indices:
                    if 1 <= idx <= len(available_methods):
                        valid_indices.append(idx - 1)  # Convert to 0-based
                    else:
                        print(f"Invalid selection: {idx}. Must be between 1 and {len(available_methods)}")
                        break
                else:
                    # All indices are valid
                    selected_methods = {}
                    for idx in valid_indices:
                        key = method_keys[idx]
                        selected_methods[key] = available_methods[key]
                    
                    print("✅ Selected methods:")
                    for method in selected_methods.values():
                        preprocessing_note = " (with preprocessing)" if method['preprocessing'] else ""
                        print(f"   • {method['name']}{preprocessing_note}")
                    
                    break
                    
            except ValueError:
                print("Invalid input. Please enter numbers separated by commas, 'all', or press Enter for default.")
    
    # Get ALS configuration if ALS is selected
    als_config = None
    if 'matrix_factorization_als' in selected_methods:
        print(f"\n⚙️  ALS CONFIGURATION (with preprocessing)")
        print("="*40)
        print("Configure ALS parameters and preprocessing:")
        
        customize = input("Customize ALS parameters? (y/n, default: n): ").lower().strip()
        
        if customize == 'y':
            try:
                factors = int(input("Number of latent factors (default: 10): ").strip() or "10")
                iterations = int(input("Number of iterations (default: 20): ").strip() or "20") 
                regularization = float(input("Regularization parameter (default: 0.1): ").strip() or "0.1")
                
                # Ask about confidence weighting for implicit feedback
                print("\n🎯 CONFIDENCE WEIGHTING FOR IMPLICIT FEEDBACK:")
                print("   Implicit data (views, purchases, clicks) can benefit from confidence weighting.")
                print("   Formula: confidence = 1 + alpha * log(1 + interaction_count)")
                use_confidence = input("Apply confidence weighting? (y/n, default: n): ").lower().strip() == 'y'
                
                alpha = 40  # default
                if use_confidence:
                    try:
                        alpha = float(input("Alpha parameter (default: 40): ").strip() or "40")
                        print(f"   ✅ Confidence weighting enabled with alpha={alpha}")
                    except ValueError:
                        print("   Invalid alpha, using default: 40")
                        alpha = 40
                else:
                    print("   ✅ Using raw interaction counts (no confidence weighting)")
                
                als_config = {
                    'factors': factors,
                    'iterations': iterations, 
                    'regularization': regularization,
                    'use_confidence': use_confidence,
                    'alpha': alpha
                }
                
                print(f"\n✅ ALS Configuration: {factors} factors, {iterations} iterations, {regularization} regularization")
                if use_confidence:
                    print(f"   🎯 Confidence weighting: Enabled (alpha={alpha})")
                else:
                    print(f"   🎯 Confidence weighting: Disabled")
                print("   🔧 Preprocessing will be applied automatically to prevent user/item dropping")
                
            except ValueError:
                print("Invalid input, using defaults")
                als_config = None
        else:
            print("   📊 Using default ALS parameters with preprocessing enabled")
    
    if not selected_methods:
        print("No methods selected. Exiting.")
        return None, None
        
    return selected_methods, als_config
    
    available_methods = {
        '1': {
            'key': 'user_based',
            'name': 'User-Based Collaborative Filtering',
            'description': 'Find users with similar preferences/behaviors'
        },
        '2': {
            'key': 'item_based', 
            'name': 'Item-Based Collaborative Filtering',
            'description': 'Find items with similar user interaction patterns'
        },
        '3': {
            'key': 'matrix_factorization_svd',
            'name': 'Matrix Factorization (SVD)',
            'description': 'Dimensionality reduction using Singular Value Decomposition'
        },
        '4': {
            'key': 'matrix_factorization_als',
            'name': 'Matrix Factorization (ALS)', 
            'description': 'Alternating Least Squares for implicit feedback data'
        }
    }
    
    print("Available methods:")
    for key, method in available_methods.items():
        print(f"{key}. {method['name']}")
        print(f"   📝 {method['description']}")
        print()
    
    print("You can select multiple methods (recommended for comparison)")
    print("Examples:")
    print("• Enter '1,2' for User-Based and Item-Based CF")
    print("• Enter '1,2,4' for User-Based, Item-Based, and ALS")
    print("• Enter 'all' to use all methods")
    print("• Enter '4' for ALS only")
    
    while True:
        selection = input("\nEnter your choice (e.g., '1,2,4' or 'all'): ").strip()
        
        if selection.lower() == 'all':
            selected_methods = list(available_methods.keys())
            break
        
        # Parse comma-separated selections
        try:
            selected_methods = [s.strip() for s in selection.split(',')]
            # Validate selections
            valid_selections = []
            for method in selected_methods:
                if method in available_methods:
                    valid_selections.append(method)
                else:
                    print(f"⚠️  Invalid selection: {method}")
            
            if valid_selections:
                selected_methods = valid_selections
                break
            else:
                print("❌ No valid methods selected. Please try again.")
                
        except Exception as e:
            print(f"❌ Invalid input format: {e}")
            print("Please use format like '1,2' or 'all'")
    
    # Convert to method info
    selected_method_info = {}
    als_config = None
    
    for method_num in selected_methods:
        method_info = available_methods[method_num]
        selected_method_info[method_info['key']] = method_info
    
    # Check if ALS is selected and configure parameters
    if 'matrix_factorization_als' in selected_method_info:
        print(f"\n🔧 ALS method selected. Configure parameters?")
        configure_als = input("Configure ALS parameters? (y/n, default: n): ").lower().strip()
        
        if configure_als == 'y':
            als_config = configure_als_parameters()
        else:
            als_config = {
                'iterations': 20,
                'factors': 10,
                'regularization': 0.1
            }
            print(f"\n✅ Using default ALS parameters: {als_config}")
    
    print(f"\n✅ Selected {len(selected_method_info)} method(s):")
    for key, info in selected_method_info.items():
        print(f"   • {info['name']}")
        if key == 'matrix_factorization_als' and als_config:
            print(f"     - Iterations: {als_config['iterations']}")
            print(f"     - Factors: {als_config['factors']}")
            print(f"     - Regularization: {als_config['regularization']}")
    
    return selected_method_info, als_config

def configure_als_parameters():
    """Allow user to configure ALS parameters"""
    print("\n" + "="*50)
    print("🔧 ALS (Alternating Least Squares) Configuration")
    print("="*50)
    
    print("ALS Parameters:")
    print("• Iterations: Number of training iterations (default: 20)")
    print("• Factors: Number of latent factors (default: 10)")
    print("• Regularization: Regularization parameter (default: 0.1)")
    print()
    
    # Get iterations
    iterations = 20  # default
    iterations_input = input("Number of iterations (press Enter for 20): ").strip()
    if iterations_input:
        try:
            iterations = int(iterations_input)
            if iterations < 1:
                print("⚠️  Iterations must be positive. Using default: 20")
                iterations = 20
            elif iterations > 1000:
                print("⚠️  Very high iterations may take long time. Consider using < 100")
        except ValueError:
            print("⚠️  Invalid input. Using default: 20")
            iterations = 20
    
    # Get factors
    factors = 10  # default
    factors_input = input("Number of factors (press Enter for 10): ").strip()
    if factors_input:
        try:
            factors = int(factors_input)
            if factors < 1:
                print("⚠️  Factors must be positive. Using default: 10")
                factors = 10
            elif factors > 100:
                print("⚠️  Very high factors may cause overfitting. Consider using < 50")
        except ValueError:
            print("⚠️  Invalid input. Using default: 10")
            factors = 10
    
    # Get regularization
    regularization = 0.1  # default
    reg_input = input("Regularization parameter (press Enter for 0.1): ").strip()
    if reg_input:
        try:
            regularization = float(reg_input)
            if regularization < 0:
                print("⚠️  Regularization must be non-negative. Using default: 0.1")
                regularization = 0.1
            elif regularization > 10:
                print("⚠️  Very high regularization may under-fit. Consider using < 1.0")
        except ValueError:
            print("⚠️  Invalid input. Using default: 0.1")
            regularization = 0.1
    
    print(f"\n✅ ALS Configuration:")
    print(f"   • Iterations: {iterations}")
    print(f"   • Factors: {factors}")
    print(f"   • Regularization: {regularization}")
    
    # Estimate training time
    if iterations <= 20:
        time_est = "Fast (< 30 seconds)"
    elif iterations <= 50:
        time_est = "Medium (30-60 seconds)"
    elif iterations <= 100:
        time_est = "Slow (1-3 minutes)"
    else:
        time_est = "Very Slow (> 3 minutes)"
    
    print(f"   • Estimated training time: {time_est}")
    
    return {
        'iterations': iterations,
        'factors': factors,
        'regularization': regularization
    }

# Step 6: Calculate similarity scores
def calculate_similarity(matrix, method="cosine"):
    if method == "cosine":
        similarity = cosine_similarity(matrix)
    elif method == "pearson":
        similarity = np.corrcoef(matrix)
    else:
        raise ValueError("Unsupported similarity method.")
    print(f"Similarity scores calculated using {method}.")
    return similarity

# Step 7: Extract trends
def extract_trends(similarity_matrix, items):
    clusters = {}
    print(f"Debug: Similarity matrix shape: {similarity_matrix.shape}")
    print(f"Debug: Items list length: {len(items)}")
    
    # Ensure matrix dimensions match items list
    matrix_size = min(similarity_matrix.shape[0], len(items))
    
    for i in range(matrix_size):
        if i >= len(items):
            break
        row = similarity_matrix[i]
        # Get sorted indices, but ensure they don't exceed items list bounds
        sorted_indices = np.argsort(-row)
        similar_items = []
        
        for j in sorted_indices:
            if j >= len(items) or j >= similarity_matrix.shape[1]:
                continue  # Skip indices that are out of bounds
            if j != i and row[j] > 0.5:
                similar_items.append(items[j])
        
        clusters[items[i]] = similar_items
    
    print("Trends extracted successfully.")
    return clusters

# Step 8: Visualize & interpret
def visualize_similarity(similarity_matrix, labels, title="Similarity Heatmap"):
    # Limit the size for better visualization
    max_size = 50
    if len(labels) > max_size:
        print(f"Matrix too large ({len(labels)} items). Showing top {max_size} items only.")
        # Take the first max_size items
        similarity_matrix = similarity_matrix[:max_size, :max_size]
        labels = labels[:max_size]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix, xticklabels=labels, yticklabels=labels, 
                cmap="coolwarm", annot=False, fmt='.2f', cbar=True)
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

def generate_both_similarity_types(result, method_name, method_key):
    """
    Generate both normalized-based and reconstructed-based similarities
    
    Args:
        result: Method result dictionary containing matrices and factors
        method_name: Display name of the method
        method_key: Method key identifier
    
    Returns:
        Dictionary with both similarity types
    """
    similarities = {
        'normalized': {
            'user_pairs_df': None,
            'item_pairs_df': None,
            'user_similarity': None,
            'item_similarity': None
        },
        'predicted': {
            'user_pairs_df': None, 
            'item_pairs_df': None,
            'user_similarity': None,
            'item_similarity': None
        }
    }
    
    # Generate normalized-based similarities (existing approach)
    if result['user_similarity'] is not None:
        print(f"   📊 Generating normalized user similarity table for {method_name}...")
        similarities['normalized']['user_pairs_df'] = generate_similarity_table(
            result['user_similarity'], result['actual_users'], 
            title=f"USER SIMILARITY - {method_name.upper()} (NORMALIZED)", top_n=25
        )
        similarities['normalized']['user_similarity'] = result['user_similarity']
    
    if result['item_similarity'] is not None:
        print(f"   📊 Generating normalized item similarity table for {method_name}...")
        similarities['normalized']['item_pairs_df'] = generate_similarity_table(
            result['item_similarity'], result['actual_items'], 
            title=f"ITEM SIMILARITY - {method_name.upper()} (NORMALIZED)", top_n=25
        )
        similarities['normalized']['item_similarity'] = result['item_similarity']
    
    # Generate reconstructed-based similarities (new approach for ALS/SVD methods)
    if result['user_factors'] is not None and result['item_factors'] is not None:
        print(f"   🎯 Generating predicted (reconstructed) similarity tables for {method_name}...")
        
        try:
            # Calculate reconstructed matrix
            reconstructed_matrix = np.dot(result['user_factors'], result['item_factors'].T)
            
            # Calculate user similarities from reconstructed matrix
            predicted_user_similarity = cosine_similarity(reconstructed_matrix)
            similarities['predicted']['user_similarity'] = predicted_user_similarity
            
            print(f"   📊 Generating predicted user similarity table for {method_name}...")
            similarities['predicted']['user_pairs_df'] = generate_similarity_table(
                predicted_user_similarity, result['actual_users'], 
                title=f"USER SIMILARITY - {method_name.upper()} (PREDICTED)", top_n=25
            )
            
            # Calculate item similarities from reconstructed matrix  
            predicted_item_similarity = cosine_similarity(reconstructed_matrix.T)
            similarities['predicted']['item_similarity'] = predicted_item_similarity
            
            print(f"   📊 Generating predicted item similarity table for {method_name}...")
            similarities['predicted']['item_pairs_df'] = generate_similarity_table(
                predicted_item_similarity, result['actual_items'], 
                title=f"ITEM SIMILARITY - {method_name.upper()} (PREDICTED)", top_n=25
            )
            
        except Exception as e:
            print(f"   ⚠️  Error generating predicted similarities for {method_name}: {e}")
    
    return similarities

def generate_similarity_table(similarity_matrix, labels, title="Similarity Table", top_n=20):
    """
    Generate a readable similarity table with values from 0-1
    
    Parameters:
    similarity_matrix: numpy array of similarity scores
    labels: list of labels for rows/columns
    title: title for the table
    top_n: number of top similarity pairs to show in console output
    
    Returns:
    Dictionary with different similarity dataframes (top_100, bottom_100, all_pairs)
    """
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    # Validate dimensions
    matrix_rows, matrix_cols = similarity_matrix.shape
    num_labels = len(labels)
    
    print(f"Debug: Matrix shape: ({matrix_rows}, {matrix_cols}), Labels: {num_labels}")
    
    if matrix_rows != num_labels or matrix_cols != num_labels:
        print(f"Warning: Dimension mismatch. Using first {min(matrix_rows, matrix_cols)} labels.")
        # Use the smaller dimension to avoid index errors
        actual_size = min(matrix_rows, matrix_cols, num_labels)
        similarity_matrix = similarity_matrix[:actual_size, :actual_size]
        labels = labels[:actual_size]
        print(f"Adjusted: Matrix shape: {similarity_matrix.shape}, Labels: {len(labels)}")
    
    # Convert similarity matrix to DataFrame
    sim_df = pd.DataFrame(similarity_matrix, index=labels, columns=labels)
    
    # Create a list to store similarity pairs
    similarity_pairs = []
    
    # Extract upper triangle (avoid duplicates and self-similarity)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if i < similarity_matrix.shape[0] and j < similarity_matrix.shape[1]:
                similarity_pairs.append({
                    'Item_1': labels[i],
                    'Item_2': labels[j],
                    'Similarity_Score': similarity_matrix[i][j],
                    'Combination_Type': 'Unknown'  # Will be updated based on score
                })
    
    if not similarity_pairs:
        print("No similarity pairs found.")
        return {'top_100': pd.DataFrame(), 'bottom_100': pd.DataFrame(), 'all_pairs': pd.DataFrame()}
    
    # Convert to DataFrame and sort by similarity score
    pairs_df = pd.DataFrame(similarity_pairs)
    pairs_df = pairs_df.sort_values('Similarity_Score', ascending=False)
    
    # Add combination type based on similarity score
    pairs_df['Combination_Type'] = pairs_df['Similarity_Score'].apply(lambda x: 
        'Excellent Match' if x >= 0.8 else
        'Strong Match' if x >= 0.6 else
        'Good Match' if x >= 0.4 else
        'Weak Match' if x >= 0.2 else
        'Poor Match'
    )
    
    # Add business recommendation
    pairs_df['Business_Recommendation'] = pairs_df['Similarity_Score'].apply(lambda x:
        'Highly Recommended for bundling/cross-sell' if x >= 0.7 else
        'Good candidate for targeted campaigns' if x >= 0.5 else
        'Consider with caution' if x >= 0.3 else
        'Not recommended - investigate reasons'
    )
    
    # Add ranking
    pairs_df['Similarity_Rank'] = range(1, len(pairs_df) + 1)
    pairs_df['Dissimilarity_Rank'] = range(len(pairs_df), 0, -1)
    
    # Get top 100 and bottom 100
    top_100 = pairs_df.head(100).copy()
    bottom_100 = pairs_df.tail(100).copy()
    
    # Add additional analysis columns
    top_100['Analysis_Category'] = 'Top Performers'
    top_100['Priority_Level'] = top_100['Similarity_Score'].apply(lambda x:
        'Critical Priority' if x >= 0.8 else
        'High Priority' if x >= 0.6 else
        'Medium Priority'
    )
    
    bottom_100['Analysis_Category'] = 'Bottom Performers'
    bottom_100['Priority_Level'] = 'Investigation Required'
    bottom_100['Potential_Issues'] = bottom_100['Similarity_Score'].apply(lambda x:
        'Extremely low compatibility' if x <= 0.1 else
        'Very poor match - check data quality' if x <= 0.2 else
        'Low synergy - market separately'
    )
    
    # Show summary statistics
    print(f"\nSummary Statistics:")
    print(f"Total pairs analyzed: {len(pairs_df)}")
    print(f"Average similarity: {pairs_df['Similarity_Score'].mean():.3f}")
    print(f"Highest similarity: {pairs_df['Similarity_Score'].max():.3f}")
    print(f"Lowest similarity: {pairs_df['Similarity_Score'].min():.3f}")
    print(f"Standard deviation: {pairs_df['Similarity_Score'].std():.3f}")
    
    # Show top N most similar pairs (for console display)
    print(f"\nTop {min(top_n, len(pairs_df))} Most Similar Pairs:")
    print("-" * 80)
    print(f"{'Rank':<5} {'Item 1':<25} {'Item 2':<25} {'Similarity':<12}")
    print("-" * 80)
    
    for idx, row in pairs_df.head(top_n).iterrows():
        rank = row['Similarity_Rank']
        sim_score = row['Similarity_Score']
        
        # Truncate long names
        item1 = row['Item_1'][:24] if len(row['Item_1']) > 24 else row['Item_1']
        item2 = row['Item_2'][:24] if len(row['Item_2']) > 24 else row['Item_2']
        
        print(f"{rank:<5} {item1:<25} {item2:<25} {sim_score:.3f} ({row['Combination_Type']})")
    
    # Show similarity distribution
    print(f"\nSimilarity Distribution:")
    print("-" * 40)
    bins = [(0.0, 0.2, "Very Low"), (0.2, 0.4, "Low"), (0.4, 0.6, "Medium"), 
            (0.6, 0.8, "High"), (0.8, 1.0, "Very High")]
    
    for min_val, max_val, label in bins:
        count = len(pairs_df[(pairs_df['Similarity_Score'] >= min_val) & 
                            (pairs_df['Similarity_Score'] < max_val)])
        percentage = (count / len(pairs_df)) * 100
        print(f"{label} ({min_val:.1f}-{max_val:.1f}): {count:4d} pairs ({percentage:5.1f}%)")
    
    # Show least similar pairs (bottom 10 for console)
    if len(pairs_df) > 10:
        print(f"\nBottom 10 Least Similar Pairs (Don't Make Sense):")
        print("-" * 80)
        print(f"{'Rank':<5} {'Item 1':<25} {'Item 2':<25} {'Similarity':<12}")
        print("-" * 80)
        
        bottom_10 = pairs_df.tail(10)
        for idx, row in bottom_10.iterrows():
            rank = row['Dissimilarity_Rank']
            sim_score = row['Similarity_Score']
            
            item1 = row['Item_1'][:24] if len(row['Item_1']) > 24 else row['Item_1']
            item2 = row['Item_2'][:24] if len(row['Item_2']) > 24 else row['Item_2']
            
            print(f"{rank:<5} {item1:<25} {item2:<25} {sim_score:.3f}")
    
    print(f"\n📊 Prepared for Excel Export:")
    print(f"   • Top 100 combinations (highest similarity)")
    print(f"   • Bottom 100 combinations (don't make sense)")
    print(f"   • Complete dataset ({len(pairs_df)} total pairs)")
    
    return {
        'top_100': top_100,
        'bottom_100': bottom_100,
        'all_pairs': pairs_df
    }

def export_similarity_table(pairs_df, filename, title, export_format='csv'):
    """Export similarity table to CSV or Excel file (CSV by default to save space)"""
    try:
        if export_format.lower() == 'excel':
            pairs_df.to_excel(filename, index=False, engine='openpyxl')
        else:
            pairs_df.to_csv(filename, index=False)
        print(f"\n✅ {title} exported to: {filename}")
    except Exception as e:
        print(f"\n❌ Error exporting {title}: {e}")

def create_enhanced_comprehensive_csv_report(user_pairs_data, item_pairs_data, predicted_user_pairs_data, predicted_item_pairs_data, user_summary, item_summary, downloads_path, filename_suffix=""):
    """Create a comprehensive CSV report with both normalized and predicted similarities"""
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"Collaborative_Filtering_Report{filename_suffix}_{timestamp}"
    
    created_files = []
    
    try:
        # Handle NORMALIZED user pairs data
        if user_pairs_data is not None:
            if isinstance(user_pairs_data, dict):
                user_top_100 = user_pairs_data.get('top_100', pd.DataFrame())
                user_bottom_100 = user_pairs_data.get('bottom_100', pd.DataFrame())
                user_all_pairs = user_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                user_all_pairs = user_pairs_data
                user_top_100 = user_pairs_data.head(100) if len(user_pairs_data) > 0 else pd.DataFrame()
                user_bottom_100 = user_pairs_data.tail(100) if len(user_pairs_data) > 0 else pd.DataFrame()
            
            # File 1: User Top 100 Similarities (Normalized)
            if not user_top_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_User_Top_100.csv")
                user_top_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 2: User Bottom 100 (Normalized)
            if not user_bottom_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_User_Bottom_100.csv")
                user_bottom_100.to_csv(filename, index=False)
                created_files.append(filename)
        
        # Handle PREDICTED user pairs data - NEW
        if predicted_user_pairs_data is not None:
            if isinstance(predicted_user_pairs_data, dict):
                predicted_user_top_100 = predicted_user_pairs_data.get('top_100', pd.DataFrame())
                predicted_user_bottom_100 = predicted_user_pairs_data.get('bottom_100', pd.DataFrame())
                predicted_user_all_pairs = predicted_user_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                predicted_user_all_pairs = predicted_user_pairs_data
                predicted_user_top_100 = predicted_user_pairs_data.head(100) if len(predicted_user_pairs_data) > 0 else pd.DataFrame()
                predicted_user_bottom_100 = predicted_user_pairs_data.tail(100) if len(predicted_user_pairs_data) > 0 else pd.DataFrame()
            
            # File 3: Predicted User Top 100 Similarities
            if not predicted_user_top_100.empty:
                filename = os.path.join(downloads_path, f"Predicted_{base_name}_User_Top_100.csv")
                predicted_user_top_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 4: Predicted User Bottom 100
            if not predicted_user_bottom_100.empty:
                filename = os.path.join(downloads_path, f"Predicted_{base_name}_User_Bottom_100.csv")
                predicted_user_bottom_100.to_csv(filename, index=False)
                created_files.append(filename)
        
        # Handle NORMALIZED item pairs data
        if item_pairs_data is not None:
            if isinstance(item_pairs_data, dict):
                item_top_100 = item_pairs_data.get('top_100', pd.DataFrame())
                item_bottom_100 = item_pairs_data.get('bottom_100', pd.DataFrame())
                item_all_pairs = item_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                item_all_pairs = item_pairs_data
                item_top_100 = item_pairs_data.head(100) if len(item_pairs_data) > 0 else pd.DataFrame()
                item_bottom_100 = item_pairs_data.tail(100) if len(item_pairs_data) > 0 else pd.DataFrame()
            
            # File 5: Item Top 100 Similarities (Normalized)
            if not item_top_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_Item_Top_100.csv")
                item_top_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 6: Item Bottom 100 (Normalized)
            if not item_bottom_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_Item_Bottom_100.csv")
                item_bottom_100.to_csv(filename, index=False)
                created_files.append(filename)
        
        # Handle PREDICTED item pairs data - NEW
        if predicted_item_pairs_data is not None:
            if isinstance(predicted_item_pairs_data, dict):
                predicted_item_top_100 = predicted_item_pairs_data.get('top_100', pd.DataFrame())
                predicted_item_bottom_100 = predicted_item_pairs_data.get('bottom_100', pd.DataFrame())
                predicted_item_all_pairs = predicted_item_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                predicted_item_all_pairs = predicted_item_pairs_data
                predicted_item_top_100 = predicted_item_pairs_data.head(100) if len(predicted_item_pairs_data) > 0 else pd.DataFrame()
                predicted_item_bottom_100 = predicted_item_pairs_data.tail(100) if len(predicted_item_pairs_data) > 0 else pd.DataFrame()
            
            # File 7: Predicted Item Top 100 Similarities
            if not predicted_item_top_100.empty:
                filename = os.path.join(downloads_path, f"Predicted_{base_name}_Item_Top_100.csv")
                predicted_item_top_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 8: Predicted Item Bottom 100
            if not predicted_item_bottom_100.empty:
                filename = os.path.join(downloads_path, f"Predicted_{base_name}_Item_Bottom_100.csv")
                predicted_item_bottom_100.to_csv(filename, index=False)
                created_files.append(filename)
        
        # Create summary file
        summary_filename = os.path.join(downloads_path, f"{base_name}_File_Summary.txt")
        with open(summary_filename, 'w') as f:
            f.write(f"Collaborative Filtering Analysis Report\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"="*60 + "\n\n")
            f.write(f"Report includes both normalized and predicted similarities:\n")
            f.write(f"- Normalized: Based on user taste patterns\n")
            f.write(f"- Predicted: Based on reconstructed rating predictions\n\n")
            f.write(f"Created {len(created_files)} CSV files:\n\n")
            for i, file in enumerate(created_files, 1):
                f.write(f"{i}. {os.path.basename(file)}\n")
            f.write(f"\nAll files are saved in: {downloads_path}\n")
        
        created_files.append(summary_filename)
        
        return created_files
        
    except Exception as e:
        print(f"❌ Error creating enhanced comprehensive CSV report: {e}")
        return []

def create_comprehensive_csv_report(user_pairs_data, item_pairs_data, user_summary, item_summary, downloads_path, filename_suffix=""):
    """Create a comprehensive CSV report with multiple files for space efficiency"""
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"Collaborative_Filtering_Report{filename_suffix}_{timestamp}"
    
    created_files = []
    
    try:
        # Handle user pairs data
        if user_pairs_data is not None:
            # Determine if we have the new dictionary format or old DataFrame format
            if isinstance(user_pairs_data, dict):
                user_top_100 = user_pairs_data.get('top_100', pd.DataFrame())
                user_bottom_100 = user_pairs_data.get('bottom_100', pd.DataFrame())
                user_all_pairs = user_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                # Old format - create top/bottom from DataFrame
                user_all_pairs = user_pairs_data
                user_top_100 = user_pairs_data.head(100) if len(user_pairs_data) > 0 else pd.DataFrame()
                user_bottom_100 = user_pairs_data.tail(100) if len(user_pairs_data) > 0 else pd.DataFrame()
            
            # File 1: User Top 100 Similarities
            if not user_top_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_User_Top_100.csv")
                user_top_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 2: User Bottom 100 (Don't Make Sense)
            if not user_bottom_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_User_Bottom_100.csv")
                user_bottom_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 3: All User Similarities (optional - can be large)
            if not user_all_pairs.empty and len(user_all_pairs) <= 10000:  # Only export if reasonable size
                filename = os.path.join(downloads_path, f"{base_name}_User_All_Pairs.csv")
                user_all_pairs.to_csv(filename, index=False)
                created_files.append(filename)
                
                # File 4: User Summary Statistics
                user_stats = pd.DataFrame({
                    'Metric': ['Total Pairs', 'Average Similarity', 'Highest Similarity', 
                              'Lowest Similarity', 'Standard Deviation', 'Top 100 Avg', 'Bottom 100 Avg'],
                    'Value': [
                        len(user_all_pairs),
                        user_all_pairs['Similarity_Score'].mean(),
                        user_all_pairs['Similarity_Score'].max(),
                        user_all_pairs['Similarity_Score'].min(),
                        user_all_pairs['Similarity_Score'].std(),
                        user_top_100['Similarity_Score'].mean() if not user_top_100.empty else 0,
                        user_bottom_100['Similarity_Score'].mean() if not user_bottom_100.empty else 0
                    ]
                })
                filename = os.path.join(downloads_path, f"{base_name}_User_Summary.csv")
                user_stats.to_csv(filename, index=False)
                created_files.append(filename)
                
                # File 5: User Distribution Analysis
                user_bins = pd.cut(user_all_pairs['Similarity_Score'], 
                                  bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 
                                  labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
                user_dist = user_bins.value_counts().reset_index()
                user_dist.columns = ['Similarity_Level', 'Count']
                user_dist['Percentage'] = (user_dist['Count'] / len(user_all_pairs) * 100).round(2)
                filename = os.path.join(downloads_path, f"{base_name}_User_Distribution.csv")
                user_dist.to_csv(filename, index=False)
                created_files.append(filename)
        
        # Handle item pairs data
        if item_pairs_data is not None:
            # Determine if we have the new dictionary format or old DataFrame format
            if isinstance(item_pairs_data, dict):
                item_top_100 = item_pairs_data.get('top_100', pd.DataFrame())
                item_bottom_100 = item_pairs_data.get('bottom_100', pd.DataFrame())
                item_all_pairs = item_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                # Old format - create top/bottom from DataFrame
                item_all_pairs = item_pairs_data
                item_top_100 = item_pairs_data.head(100) if len(item_pairs_data) > 0 else pd.DataFrame()
                item_bottom_100 = item_pairs_data.tail(100) if len(item_pairs_data) > 0 else pd.DataFrame()
            
            # File 6: Item Top 100 Similarities
            if not item_top_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_Item_Top_100.csv")
                item_top_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 7: Item Bottom 100 (Don't Make Sense)
            if not item_bottom_100.empty:
                filename = os.path.join(downloads_path, f"{base_name}_Item_Bottom_100.csv")
                item_bottom_100.to_csv(filename, index=False)
                created_files.append(filename)
            
            # File 8: All Item Similarities (optional - can be large)
            if not item_all_pairs.empty and len(item_all_pairs) <= 10000:  # Only export if reasonable size
                filename = os.path.join(downloads_path, f"{base_name}_Item_All_Pairs.csv")
                item_all_pairs.to_csv(filename, index=False)
                created_files.append(filename)
                
                # File 9: Item Summary Statistics
                item_stats = pd.DataFrame({
                    'Metric': ['Total Pairs', 'Average Similarity', 'Highest Similarity', 
                              'Lowest Similarity', 'Standard Deviation', 'Top 100 Avg', 'Bottom 100 Avg'],
                    'Value': [
                        len(item_all_pairs),
                        item_all_pairs['Similarity_Score'].mean(),
                        item_all_pairs['Similarity_Score'].max(),
                        item_all_pairs['Similarity_Score'].min(),
                        item_all_pairs['Similarity_Score'].std(),
                        item_top_100['Similarity_Score'].mean() if not item_top_100.empty else 0,
                        item_bottom_100['Similarity_Score'].mean() if not item_bottom_100.empty else 0
                    ]
                })
                filename = os.path.join(downloads_path, f"{base_name}_Item_Summary.csv")
                item_stats.to_csv(filename, index=False)
                created_files.append(filename)
                
                # File 10: Item Distribution Analysis
                item_bins = pd.cut(item_all_pairs['Similarity_Score'], 
                                  bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 
                                  labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
                item_dist = item_bins.value_counts().reset_index()
                item_dist.columns = ['Similarity_Level', 'Count']
                item_dist['Percentage'] = (item_dist['Count'] / len(item_all_pairs) * 100).round(2)
                filename = os.path.join(downloads_path, f"{base_name}_Item_Distribution.csv")
                item_dist.to_csv(filename, index=False)
                created_files.append(filename)
        
        # Create a summary file listing all created files
        summary_filename = os.path.join(downloads_path, f"{base_name}_File_Summary.txt")
        with open(summary_filename, 'w') as f:
            f.write(f"Collaborative Filtering Analysis Report\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"="*50 + "\n\n")
            f.write(f"Created {len(created_files)} CSV files:\n\n")
            for i, file in enumerate(created_files, 1):
                f.write(f"{i}. {os.path.basename(file)}\n")
            f.write(f"\nAll files are saved in: {downloads_path}\n")
        
        created_files.append(summary_filename)
        
        print(f"\n📊 Comprehensive CSV report created successfully!")
        print(f"   📁 {len(created_files)} files created in: {downloads_path}")
        print(f"   📄 File list saved to: {os.path.basename(summary_filename)}")
        
        return created_files
        
    except Exception as e:
        print(f"\n❌ Error creating comprehensive CSV report: {e}")
        return []

def create_comprehensive_excel_report(user_pairs_data, item_pairs_data, user_summary, item_summary, downloads_path, filename_suffix=""):
    """Create a comprehensive Excel report with multiple sheets including top 100 and bottom 100"""
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"Collaborative_Filtering_Report{filename_suffix}_{timestamp}.xlsx"
    filename = os.path.join(downloads_path, base_name)
    
    try:
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            
            # Handle user pairs data
            if user_pairs_data is not None:
                # Determine if we have the new dictionary format or old DataFrame format
                if isinstance(user_pairs_data, dict):
                    user_top_100 = user_pairs_data.get('top_100', pd.DataFrame())
                    user_bottom_100 = user_pairs_data.get('bottom_100', pd.DataFrame())
                    user_all_pairs = user_pairs_data.get('all_pairs', pd.DataFrame())
                else:
                    # Old format - create top/bottom from DataFrame
                    user_all_pairs = user_pairs_data
                    user_top_100 = user_pairs_data.head(100) if len(user_pairs_data) > 0 else pd.DataFrame()
                    user_bottom_100 = user_pairs_data.tail(100) if len(user_pairs_data) > 0 else pd.DataFrame()
                
                # Sheet 1: User Top 100 Similarities
                if not user_top_100.empty:
                    user_top_100.to_excel(writer, sheet_name='User_Top_100', index=False)
                
                # Sheet 2: User Bottom 100 (Don't Make Sense)
                if not user_bottom_100.empty:
                    user_bottom_100.to_excel(writer, sheet_name='User_Bottom_100', index=False)
                
                # Sheet 3: All User Similarities
                if not user_all_pairs.empty:
                    user_all_pairs.to_excel(writer, sheet_name='User_All_Pairs', index=False)
                    
                    # Sheet 4: User Summary Statistics
                    user_stats = pd.DataFrame({
                        'Metric': ['Total Pairs', 'Average Similarity', 'Highest Similarity', 
                                  'Lowest Similarity', 'Standard Deviation', 'Top 100 Avg', 'Bottom 100 Avg'],
                        'Value': [
                            len(user_all_pairs),
                            user_all_pairs['Similarity_Score'].mean(),
                            user_all_pairs['Similarity_Score'].max(),
                            user_all_pairs['Similarity_Score'].min(),
                            user_all_pairs['Similarity_Score'].std(),
                            user_top_100['Similarity_Score'].mean() if not user_top_100.empty else 0,
                            user_bottom_100['Similarity_Score'].mean() if not user_bottom_100.empty else 0
                        ]
                    })
                    user_stats.to_excel(writer, sheet_name='User_Summary', index=False)
                    
                    # Sheet 5: User Distribution Analysis
                    user_bins = pd.cut(user_all_pairs['Similarity_Score'], 
                                      bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 
                                      labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
                    user_dist = user_bins.value_counts().reset_index()
                    user_dist.columns = ['Similarity_Level', 'Count']
                    user_dist['Percentage'] = (user_dist['Count'] / len(user_all_pairs) * 100).round(2)
                    user_dist.to_excel(writer, sheet_name='User_Distribution', index=False)
            
            # Handle item pairs data
            if item_pairs_data is not None:
                # Determine if we have the new dictionary format or old DataFrame format
                if isinstance(item_pairs_data, dict):
                    item_top_100 = item_pairs_data.get('top_100', pd.DataFrame())
                    item_bottom_100 = item_pairs_data.get('bottom_100', pd.DataFrame())
                    item_all_pairs = item_pairs_data.get('all_pairs', pd.DataFrame())
                else:
                    # Old format - create top/bottom from DataFrame
                    item_all_pairs = item_pairs_data
                    item_top_100 = item_pairs_data.head(100) if len(item_pairs_data) > 0 else pd.DataFrame()
                    item_bottom_100 = item_pairs_data.tail(100) if len(item_pairs_data) > 0 else pd.DataFrame()
                
                # Sheet 6: Item Top 100 Similarities
                if not item_top_100.empty:
                    item_top_100.to_excel(writer, sheet_name='Item_Top_100', index=False)
                
                # Sheet 7: Item Bottom 100 (Don't Make Sense)
                if not item_bottom_100.empty:
                    item_bottom_100.to_excel(writer, sheet_name='Item_Bottom_100', index=False)
                
                # Sheet 8: All Item Similarities
                if not item_all_pairs.empty:
                    item_all_pairs.to_excel(writer, sheet_name='Item_All_Pairs', index=False)
                    
                    # Sheet 9: Item Summary Statistics
                    item_stats = pd.DataFrame({
                        'Metric': ['Total Pairs', 'Average Similarity', 'Highest Similarity', 
                                  'Lowest Similarity', 'Standard Deviation', 'Top 100 Avg', 'Bottom 100 Avg'],
                        'Value': [
                            len(item_all_pairs),
                            item_all_pairs['Similarity_Score'].mean(),
                            item_all_pairs['Similarity_Score'].max(),
                            item_all_pairs['Similarity_Score'].min(),
                            item_all_pairs['Similarity_Score'].std(),
                            item_top_100['Similarity_Score'].mean() if not item_top_100.empty else 0,
                            item_bottom_100['Similarity_Score'].mean() if not item_bottom_100.empty else 0
                        ]
                    })
                    item_stats.to_excel(writer, sheet_name='Item_Summary', index=False)
                    
                    # Sheet 10: Item Distribution Analysis
                    item_bins = pd.cut(item_all_pairs['Similarity_Score'], 
                                      bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 
                                      labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
                    item_dist = item_bins.value_counts().reset_index()
                    item_dist.columns = ['Similarity_Level', 'Count']
                    item_dist['Percentage'] = (item_dist['Count'] / len(item_all_pairs) * 100).round(2)
                    item_dist.to_excel(writer, sheet_name='Item_Distribution', index=False)
            
            # Sheet 11: Business Recommendations (Combined top performers)
            recommendations_data = []
            
            if user_pairs_data and isinstance(user_pairs_data, dict) and not user_pairs_data['top_100'].empty:
                for _, row in user_pairs_data['top_100'].head(50).iterrows():
                    recommendations_data.append({
                        'Category': 'User Pairs',
                        'Item_1': row['Item_1'],
                        'Item_2': row['Item_2'],
                        'Similarity_Score': row['Similarity_Score'],
                        'Combination_Type': row.get('Combination_Type', 'Strong Match'),
                        'Business_Recommendation': row.get('Business_Recommendation', 'Cross-sell opportunity'),
                        'Priority_Level': row.get('Priority_Level', 'High Priority')
                    })
            
            if item_pairs_data and isinstance(item_pairs_data, dict) and not item_pairs_data['top_100'].empty:
                for _, row in item_pairs_data['top_100'].head(50).iterrows():
                    recommendations_data.append({
                        'Category': 'Item Pairs',
                        'Item_1': row['Item_1'],
                        'Item_2': row['Item_2'],
                        'Similarity_Score': row['Similarity_Score'],
                        'Combination_Type': row.get('Combination_Type', 'Strong Match'),
                        'Business_Recommendation': row.get('Business_Recommendation', 'Bundle opportunity'),
                        'Priority_Level': row.get('Priority_Level', 'High Priority')
                    })
            
            if recommendations_data:
                recommendations = pd.DataFrame(recommendations_data)
                recommendations = recommendations.sort_values('Similarity_Score', ascending=False)
                recommendations.to_excel(writer, sheet_name='Business_Recommendations', index=False)
            
            # Sheet 12: Investigation Required (Combined bottom performers)
            investigation_data = []
            
            if user_pairs_data and isinstance(user_pairs_data, dict) and not user_pairs_data['bottom_100'].empty:
                for _, row in user_pairs_data['bottom_100'].head(50).iterrows():
                    investigation_data.append({
                        'Category': 'User Pairs',
                        'Item_1': row['Item_1'],
                        'Item_2': row['Item_2'],
                        'Similarity_Score': row['Similarity_Score'],
                        'Issues': row.get('Potential_Issues', 'Low compatibility'),
                        'Action_Required': 'Review user segmentation strategy'
                    })
            
            if item_pairs_data and isinstance(item_pairs_data, dict) and not item_pairs_data['bottom_100'].empty:
                for _, row in item_pairs_data['bottom_100'].head(50).iterrows():
                    investigation_data.append({
                        'Category': 'Item Pairs',
                        'Item_1': row['Item_1'],
                        'Item_2': row['Item_2'],
                        'Similarity_Score': row['Similarity_Score'],
                        'Issues': row.get('Potential_Issues', 'Poor item synergy'),
                        'Action_Required': 'Market separately or investigate data quality'
                    })
            
            if investigation_data:
                investigation = pd.DataFrame(investigation_data)
                investigation = investigation.sort_values('Similarity_Score', ascending=True)
                investigation.to_excel(writer, sheet_name='Investigation_Required', index=False)
        
        print(f"\n📊 Comprehensive Excel report created: {filename}")
        print(f"📁 Report contains detailed analysis with top 100 and bottom 100 combinations")
        return filename
        
    except Exception as e:
        print(f"\n❌ Error creating Excel report: {e}")
        return None

def create_multi_method_csv_report(all_method_results, output_path):
    """Create a comprehensive CSV report comparing results from multiple collaborative filtering methods"""
    try:
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"Multi_Method_Collaborative_Filtering_{timestamp}"
        created_files = []
        
        # File 1: Method Overview
        method_overview = []
        for method_key, result in all_method_results.items():
            config = result['config']
            method_overview.append({
                'Method': result['method_name'],
                'User_Column': config['user'],
                'Item_Column': config['item'],
                'Value_Column': config['value'],
                'Total_Users': len(result['users']) if result['users'] is not None else 0,
                'Total_Items': len(result['items']) if result['items'] is not None else 0,
                'Has_User_Similarity': 'Yes' if result['user_pairs_df'] is not None else 'No',
                'Has_Item_Similarity': 'Yes' if result['item_pairs_df'] is not None else 'No',
                'Has_Predicted_User_Similarity': 'Yes' if result.get('predicted_user_pairs_df') is not None else 'No',
                'Has_Predicted_Item_Similarity': 'Yes' if result.get('predicted_item_pairs_df') is not None else 'No'
            })
        
        overview_df = pd.DataFrame(method_overview)
        overview_filename = os.path.join(output_path, f"{base_name}_Method_Overview.csv")
        overview_df.to_csv(overview_filename, index=False)
        created_files.append(overview_filename)
        
        # Files 2+: Individual method results (top 100 only to save space)
        for method_key, result in all_method_results.items():
            method_name_clean = method_key.replace('_', ' ').title().replace(' ', '_')
            
            # NORMALIZED User similarities for this method (top 100 only)
            if result['user_pairs_df'] is not None:
                user_pairs_data = result['user_pairs_df']
                if isinstance(user_pairs_data, dict) and 'top_100' in user_pairs_data:
                    user_data = user_pairs_data['top_100']
                else:
                    user_data = user_pairs_data
                
                if not user_data.empty:
                    filename = os.path.join(output_path, f"{base_name}_{method_name_clean}_Users_Top100.csv")
                    user_data.head(100).to_csv(filename, index=False)
                    created_files.append(filename)
            
            # PREDICTED User similarities for this method (top 100 only) - NEW
            if result.get('predicted_user_pairs_df') is not None:
                predicted_user_pairs_data = result['predicted_user_pairs_df']
                if isinstance(predicted_user_pairs_data, dict) and 'top_100' in predicted_user_pairs_data:
                    predicted_user_data = predicted_user_pairs_data['top_100']
                else:
                    predicted_user_data = predicted_user_pairs_data
                
                if not predicted_user_data.empty:
                    filename = os.path.join(output_path, f"Predicted_{base_name}_{method_name_clean}_Users_Top100.csv")
                    predicted_user_data.head(100).to_csv(filename, index=False)
                    created_files.append(filename)
            
            # NORMALIZED Item similarities for this method (top 100 only)
            if result['item_pairs_df'] is not None:
                item_pairs_data = result['item_pairs_df']
                if isinstance(item_pairs_data, dict) and 'top_100' in item_pairs_data:
                    item_data = item_pairs_data['top_100']
                else:
                    item_data = item_pairs_data
                
                if not item_data.empty:
                    filename = os.path.join(output_path, f"{base_name}_{method_name_clean}_Items_Top100.csv")
                    item_data.head(100).to_csv(filename, index=False)
                    created_files.append(filename)
            
            # PREDICTED Item similarities for this method (top 100 only) - NEW
            if result.get('predicted_item_pairs_df') is not None:
                predicted_item_pairs_data = result['predicted_item_pairs_df']
                if isinstance(predicted_item_pairs_data, dict) and 'top_100' in predicted_item_pairs_data:
                    predicted_item_data = predicted_item_pairs_data['top_100']
                else:
                    predicted_item_data = predicted_item_pairs_data
                
                if not predicted_item_data.empty:
                    filename = os.path.join(output_path, f"Predicted_{base_name}_{method_name_clean}_Items_Top100.csv")
                    predicted_item_data.head(100).to_csv(filename, index=False)
                    created_files.append(filename)
        
        # Summary comparison file
        comparison_data = []
        for method_key, result in all_method_results.items():
            # NORMALIZED user similarities
            if result['user_pairs_df'] is not None:
                user_pairs_data = result['user_pairs_df']
                if isinstance(user_pairs_data, dict) and 'all_pairs' in user_pairs_data:
                    user_data = user_pairs_data['all_pairs']
                else:
                    user_data = user_pairs_data
                
                if not user_data.empty:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'User Similarity (Normalized)',
                        'Total_Pairs': len(user_data),
                        'Average_Similarity': user_data['Similarity_Score'].mean(),
                        'Max_Similarity': user_data['Similarity_Score'].max(),
                        'Min_Similarity': user_data['Similarity_Score'].min(),
                        'Std_Similarity': user_data['Similarity_Score'].std(),
                        'High_Similarity_Count': len(user_data[user_data['Similarity_Score'] >= 0.7])
                    })
            
            # PREDICTED user similarities - NEW
            if result.get('predicted_user_pairs_df') is not None:
                predicted_user_pairs_data = result['predicted_user_pairs_df']
                if isinstance(predicted_user_pairs_data, dict) and 'all_pairs' in predicted_user_pairs_data:
                    predicted_user_data = predicted_user_pairs_data['all_pairs']
                else:
                    predicted_user_data = predicted_user_pairs_data
                
                if not predicted_user_data.empty:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'User Similarity (Predicted)',
                        'Total_Pairs': len(predicted_user_data),
                        'Average_Similarity': predicted_user_data['Similarity_Score'].mean(),
                        'Max_Similarity': predicted_user_data['Similarity_Score'].max(),
                        'Min_Similarity': predicted_user_data['Similarity_Score'].min(),
                        'Std_Similarity': predicted_user_data['Similarity_Score'].std(),
                        'High_Similarity_Count': len(predicted_user_data[predicted_user_data['Similarity_Score'] >= 0.7])
                    })
            
            # NORMALIZED item similarities
            if result['item_pairs_df'] is not None:
                item_pairs_data = result['item_pairs_df']
                if isinstance(item_pairs_data, dict) and 'all_pairs' in item_pairs_data:
                    item_data = item_pairs_data['all_pairs']
                else:
                    item_data = item_pairs_data
                
                if not item_data.empty:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'Item Similarity (Normalized)', 
                        'Total_Pairs': len(item_data),
                        'Average_Similarity': item_data['Similarity_Score'].mean(),
                        'Max_Similarity': item_data['Similarity_Score'].max(),
                        'Min_Similarity': item_data['Similarity_Score'].min(),
                        'Std_Similarity': item_data['Similarity_Score'].std(),
                        'High_Similarity_Count': len(item_data[item_data['Similarity_Score'] >= 0.7])
                    })
            
            # PREDICTED item similarities - NEW
            if result.get('predicted_item_pairs_df') is not None:
                predicted_item_pairs_data = result['predicted_item_pairs_df']
                if isinstance(predicted_item_pairs_data, dict) and 'all_pairs' in predicted_item_pairs_data:
                    predicted_item_data = predicted_item_pairs_data['all_pairs']
                else:
                    predicted_item_data = predicted_item_pairs_data
                
                if not predicted_item_data.empty:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'Item Similarity (Predicted)', 
                        'Total_Pairs': len(predicted_item_data),
                        'Average_Similarity': predicted_item_data['Similarity_Score'].mean(),
                        'Max_Similarity': predicted_item_data['Similarity_Score'].max(),
                        'Min_Similarity': predicted_item_data['Similarity_Score'].min(),
                        'Std_Similarity': predicted_item_data['Similarity_Score'].std(),
                        'High_Similarity_Count': len(predicted_item_data[predicted_item_data['Similarity_Score'] >= 0.7])
                    })
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            comparison_filename = os.path.join(output_path, f"{base_name}_Method_Comparison.csv")
            comparison_df.to_csv(comparison_filename, index=False)
            created_files.append(comparison_filename)
        
        # Create a summary file listing all created files
        summary_filename = os.path.join(output_path, f"{base_name}_File_Summary.txt")
        with open(summary_filename, 'w') as f:
            f.write(f"Multi-Method Collaborative Filtering Analysis Report\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"="*60 + "\n\n")
            f.write(f"Analyzed Methods:\n")
            for method_key, result in all_method_results.items():
                f.write(f"- {result['method_name']}\n")
            f.write(f"\nCreated {len(created_files)} CSV files:\n\n")
            for i, file in enumerate(created_files, 1):
                f.write(f"{i}. {os.path.basename(file)}\n")
            f.write(f"\nAll files are saved in: {output_path}\n")
            f.write(f"\nNote: Only top 100 results per method are included to save space.\n")
        
        created_files.append(summary_filename)
        
        print(f"\n📊 Multi-method CSV report created successfully!")
        print(f"   📁 {len(created_files)} files created")
        print(f"   💾 Space-efficient CSV format used")
        print(f"   📄 File list: {os.path.basename(summary_filename)}")
        
        return overview_filename
        
    except Exception as e:
        print(f"\n❌ Error creating multi-method CSV report: {e}")
        return None

def create_multi_method_excel_report(all_method_results, output_file):
    """Create a comprehensive Excel report comparing results from multiple collaborative filtering methods"""
    try:
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Sheet 1: Method Overview
            method_overview = []
            for method_key, result in all_method_results.items():
                config = result['config']
                method_overview.append({
                    'Method': result['method_name'],
                    'User_Column': config['user'],
                    'Item_Column': config['item'],
                    'Value_Column': config['value'],
                    'Total_Users': len(result['users']) if result['users'] is not None else 0,
                    'Total_Items': len(result['items']) if result['items'] is not None else 0,
                    'Has_User_Similarity': 'Yes' if result['user_pairs_df'] is not None else 'No',
                    'Has_Item_Similarity': 'Yes' if result['item_pairs_df'] is not None else 'No'
                })
            
            overview_df = pd.DataFrame(method_overview)
            overview_df.to_excel(writer, sheet_name='Method_Overview', index=False)
            
            # Sheets 2+: Individual method results
            sheet_counter = 2
            
            for method_key, result in all_method_results.items():
                method_name_short = method_key.replace('_', ' ').title()
                
                # User similarities for this method
                if result['user_pairs_df'] is not None:
                    sheet_name = f"{method_name_short}_Users"[:31]  # Excel sheet name limit
                    result['user_pairs_df'].head(100).to_excel(writer, sheet_name=sheet_name, index=False)
                
                # Item similarities for this method
                if result['item_pairs_df'] is not None:
                    sheet_name = f"{method_name_short}_Items"[:31]  # Excel sheet name limit
                    result['item_pairs_df'].head(100).to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Summary comparison sheet
            comparison_data = []
            for method_key, result in all_method_results.items():
                if result['user_pairs_df'] is not None:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'User Similarity',
                        'Total_Pairs': len(result['user_pairs_df']),
                        'Average_Similarity': result['user_pairs_df']['Similarity_Score'].mean(),
                        'Max_Similarity': result['user_pairs_df']['Similarity_Score'].max(),
                        'High_Similarity_Count': len(result['user_pairs_df'][result['user_pairs_df']['Similarity_Score'] >= 0.7])
                    })
                
                if result['item_pairs_df'] is not None:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'Item Similarity', 
                        'Total_Pairs': len(result['item_pairs_df']),
                        'Average_Similarity': result['item_pairs_df']['Similarity_Score'].mean(),
                        'Max_Similarity': result['item_pairs_df']['Similarity_Score'].max(),
                        'High_Similarity_Count': len(result['item_pairs_df'][result['item_pairs_df']['Similarity_Score'] >= 0.7])
                    })
            
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df.to_excel(writer, sheet_name='Method_Comparison', index=False)
        
        print(f"\n📊 Multi-method Excel report created: {output_file}")
        print(f"📁 Report contains comparison across {len(all_method_results)} method(s)")
        return output_file
        
    except Exception as e:
        print(f"\n❌ Error creating multi-method Excel report: {e}")
        return None

def visualize_network(similarity_matrix, labels, threshold=0.5):
    G = nx.Graph()
    n_rows, n_cols = similarity_matrix.shape
    n = min(n_rows, n_cols, len(labels))  # Use the smallest dimension
    
    for i in range(n):
        for j in range(i+1, n):  # Only iterate upper triangle to avoid duplicates
            if i < n_rows and j < n_cols and similarity_matrix[i, j] > threshold:
                G.add_edge(labels[i], labels[j], weight=similarity_matrix[i, j])
    
    if len(G.edges()) == 0:
        print(f"No connections found with threshold {threshold}. Try lowering the threshold.")
        return
    
    print(f"Network graph created with {len(G.nodes())} nodes and {len(G.edges())} edges")
    plt.figure(figsize=(15, 10))
    pos = nx.spring_layout(G, k=2, iterations=100)
    nx.draw(G, pos, with_labels=True, node_color="lightblue", edge_color="gray", 
            node_size=800, font_size=6, font_weight='bold')
    plt.title(f"Network Graph (threshold: {threshold})")
    plt.tight_layout()
    plt.show()

def user_provided_matrix_analysis():
    """
    Analyze user-provided CSV/Excel matrices with dual matrix support:
    - Reconstructed Matrix: For predictions and recommendations
    - Normalized Matrix: For similarity calculations (eliminates scale bias)
    """
    print("\n📊 USER-PROVIDED DUAL MATRIX ANALYSIS")
    print("="*60)
    print("Load TWO matrices for comprehensive analysis:")
    print("🔮 RECONSTRUCTED MATRIX: For predictions & recommendations")
    print("   ➤ Use this matrix to find top predicted items for a user")
    print("   ➤ Identify users likely to enjoy a given item")
    print("   ➤ Great for 'if user had rated this, what would it be?' scenarios")
    print()
    print("⚖️  NORMALIZED MATRIX: For fair similarity calculations") 
    print("   ➤ Compute user–user or item–item similarities fairly")
    print("   ➤ Eliminates scale bias between users/items")
    print("   ➤ Better baseline for comparison metrics")
    print()
    print("Supported formats: CSV (.csv) or Excel (.xlsx)")
    print()
    
    # Get reconstructed matrix file path
    print("🔮 STEP 1: Load Reconstructed Matrix (for predictions)")
    reconstructed_path = input("📁 Enter path to RECONSTRUCTED matrix file: ").strip()
    reconstructed_path = reconstructed_path.strip('"\'')  # Remove quotes
    
    if not os.path.isfile(reconstructed_path):
        print(f"❌ Error: Reconstructed matrix file not found at {reconstructed_path}")
        return
    
    # Get normalized matrix file path
    print("\n⚖️  STEP 2: Load Normalized Matrix (for similarities)")
    normalized_path = input("📁 Enter path to NORMALIZED matrix file: ").strip()
    normalized_path = normalized_path.strip('"\'')  # Remove quotes
    
    if not os.path.isfile(normalized_path):
        print(f"❌ Error: Normalized matrix file not found at {normalized_path}")
        return
    
    
    try:
        # Load reconstructed matrix
        print(f"\n🔄 Loading RECONSTRUCTED matrix from {reconstructed_path}...")
        
        if reconstructed_path.lower().endswith('.csv'):
            # Try different separators for CSV
            try:
                reconstructed_df = pd.read_csv(reconstructed_path, index_col=0)
            except:
                try:
                    reconstructed_df = pd.read_csv(reconstructed_path, sep=';', index_col=0)
                except:
                    reconstructed_df = pd.read_csv(reconstructed_path, sep='\t', index_col=0)
        else:
            # Excel file
            reconstructed_df = pd.read_excel(reconstructed_path, index_col=0)
        
        print(f"✅ Reconstructed matrix loaded successfully!")
        print(f"   📊 Dimensions: {reconstructed_df.shape[0]} users × {reconstructed_df.shape[1]} items")
        print(f"   📈 Data type: {reconstructed_df.dtypes.iloc[0]}")
        
        # Load normalized matrix
        print(f"\n🔄 Loading NORMALIZED matrix from {normalized_path}...")
        
        if normalized_path.lower().endswith('.csv'):
            # Try different separators for CSV
            try:
                normalized_df = pd.read_csv(normalized_path, index_col=0)
            except:
                try:
                    normalized_df = pd.read_csv(normalized_path, sep=';', index_col=0)
                except:
                    normalized_df = pd.read_csv(normalized_path, sep='\t', index_col=0)
        else:
            # Excel file
            normalized_df = pd.read_excel(normalized_path, index_col=0)
        
        print(f"✅ Normalized matrix loaded successfully!")
        print(f"   📊 Dimensions: {normalized_df.shape[0]} users × {normalized_df.shape[1]} items")
        print(f"   📈 Data type: {normalized_df.dtypes.iloc[0]}")
        
        # Verify dimensions match
        if reconstructed_df.shape != normalized_df.shape:
            print(f"\n⚠️  WARNING: Matrix dimensions don't match!")
            print(f"   🔮 Reconstructed: {reconstructed_df.shape}")
            print(f"   ⚖️  Normalized: {normalized_df.shape}")
            print(f"   📝 Recommendation: Ensure both matrices have same users×items structure")
        else:
            print(f"\n✅ Matrix dimensions match perfectly!")
        
        # Show samples of both matrices
        print(f"\n📋 Reconstructed Matrix Sample (first 5x5):")
        print(reconstructed_df.iloc[:5, :5])
        
        print(f"\n📋 Normalized Matrix Sample (first 5x5):")
        print(normalized_df.iloc[:5, :5])
        
        # Verify matrices are numeric
        if not reconstructed_df.select_dtypes(include=[np.number]).shape[1] == reconstructed_df.shape[1]:
            print(f"\n⚠️  Warning: Reconstructed matrix contains non-numeric data. Converting...")
            reconstructed_df = reconstructed_df.apply(pd.to_numeric, errors='coerce')
            reconstructed_df = reconstructed_df.fillna(0)
        
        if not normalized_df.select_dtypes(include=[np.number]).shape[1] == normalized_df.shape[1]:
            print(f"\n⚠️  Warning: Normalized matrix contains non-numeric data. Converting...")
            normalized_df = normalized_df.apply(pd.to_numeric, errors='coerce')
            normalized_df = normalized_df.fillna(0)
        
        # Calculate similarities using NORMALIZED matrix (eliminates scale bias)
        print(f"\n🔄 Calculating similarities using NORMALIZED matrix...")
        
        # User similarities (cosine similarity between rows)
        user_similarity_matrix = cosine_similarity(normalized_df.fillna(0))
        user_similarity_df = pd.DataFrame(
            user_similarity_matrix, 
            index=normalized_df.index, 
            columns=normalized_df.index
        )
        
        # Item similarities (cosine similarity between columns) 
        item_similarity_matrix = cosine_similarity(normalized_df.fillna(0).T)
        item_similarity_df = pd.DataFrame(
            item_similarity_matrix,
            index=normalized_df.columns,
            columns=normalized_df.columns
        )
        
        # Interactive selection with dual matrix approach
        while True:
            print(f"\n🔍 DUAL MATRIX ANALYSIS - WHAT WOULD YOU LIKE TO FIND?")
            print("="*70)
            print("🔮 PREDICTION-BASED ANALYSIS (Using Reconstructed Matrix):")
            print("   1. Find TOP predicted items for a specific USER (Interactive)")
            print("   2. Find USERS most likely to enjoy a specific ITEM (Interactive)") 
            print()
            print("⚖️  SIMILARITY-BASED ANALYSIS (Using Normalized Matrix):")
            print("   3. Find users SIMILAR to a specific USER (Interactive)")
            print("   4. Find items SIMILAR to a specific ITEM (Interactive)")
            print()
            print("📊 BATCH ANALYSIS (Generate comprehensive reports):")
            print("   5. 🚀 Generate ALL 4 batch files (Complete analysis for all users/items)")
            print()
            print("   q. Return to main menu")
            
            choice = input(f"\nEnter your choice (1/2/3/4/5/q): ").strip().lower()
            
            if choice == 'q':
                break
                
            elif choice == '1':
                # Predicted items for user using RECONSTRUCTED matrix
                users = list(reconstructed_df.index)
                print(f"\n🔮 PREDICTED ITEMS FOR USER (Using Reconstructed Matrix)")
                print("="*60)
                print(f"👥 Available Users: {len(users)}")
                print(f"💡 Examples: {', '.join([str(u) for u in users[:5]])}")
                
                target_user = input(f"\n🎯 Enter USER for item predictions: ").strip()
                
                if target_user not in users:
                    # Try to find exact match by converting types
                    target_user_matches = [u for u in users if str(u) == target_user]
                    if target_user_matches:
                        target_user = target_user_matches[0]
                    else:
                        print(f"❌ User '{target_user}' not found in reconstructed matrix.")
                        continue
                
                # Get top 50 predicted items for this user
                user_predictions = reconstructed_df.loc[target_user].sort_values(ascending=False).head(50)
                
                print(f"\n🔮 TOP 50 PREDICTED ITEMS FOR USER '{target_user}'")
                print("   (Based on Reconstructed Matrix - Model's Inference)")
                print("-" * 90)
                print(f"{'Rank':<5} {'Predicted Item':<50} {'Prediction Score':<15} {'Confidence':<15}")
                print("-" * 90)
                
                for idx, (item, prediction_score) in enumerate(user_predictions.items()):
                    confidence = get_prediction_confidence(prediction_score)
                    print(f"{idx+1:<5} {str(item)[:49]:<50} {prediction_score:>12.3f} {'':>3} {confidence:<15}")
                
                # Save results
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
                downloads_path.mkdir(parents=True, exist_ok=True)
                
                # Create formatted DataFrame
                predicted_items_formatted = []
                for idx, (item, prediction_score) in enumerate(user_predictions.items()):
                    confidence = get_prediction_confidence(prediction_score)
                    predicted_items_formatted.append({
                        'Rank': idx + 1,
                        'Predicted Item': item,
                        'Prediction Score': f"{prediction_score:.3f}",
                        'Confidence': confidence,
                        'Analysis Type': 'Reconstructed Matrix Predictions',
                        'Source': 'User Provided Dual Matrix'
                    })
                
                predicted_items_df = pd.DataFrame(predicted_items_formatted)
                predictions_csv_path = downloads_path / f"UserPredictions_{target_user}_TopItems_{timestamp}.csv"
                predicted_items_df.to_csv(predictions_csv_path, index=False)
                print(f"\n💾 Results saved: {predictions_csv_path}")
                
            elif choice == '2':
                # Users likely to enjoy item using RECONSTRUCTED matrix
                items = list(reconstructed_df.columns)
                print(f"\n🔮 USERS LIKELY TO ENJOY ITEM (Using Reconstructed Matrix)")
                print("="*60)
                print(f"🛍️ Available Items: {len(items)}")
                print(f"💡 Examples: {', '.join([str(i) for i in items[:5]])}")
                
                target_item = input(f"\n🎯 Enter ITEM to find likely users: ").strip()
                
                if target_item not in items:
                    # Try to find exact match by converting types
                    target_item_matches = [i for i in items if str(i) == target_item]
                    if target_item_matches:
                        target_item = target_item_matches[0]
                    else:
                        print(f"❌ Item '{target_item}' not found in reconstructed matrix.")
                        continue
                
                # Get top 50 users likely to enjoy this item
                item_predictions = reconstructed_df[target_item].sort_values(ascending=False).head(50)
                
                print(f"\n🔮 TOP 50 USERS LIKELY TO ENJOY ITEM '{target_item}'")
                print("   (Based on Reconstructed Matrix - Model's Inference)")
                print("-" * 90)
                print(f"{'Rank':<5} {'User':<40} {'Prediction Score':<15} {'Confidence':<15}")
                print("-" * 90)
                
                for idx, (user, prediction_score) in enumerate(item_predictions.items()):
                    confidence = get_prediction_confidence(prediction_score)
                    print(f"{idx+1:<5} {str(user)[:39]:<40} {prediction_score:>12.3f} {'':>3} {confidence:<15}")
                
                # Save results
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
                downloads_path.mkdir(parents=True, exist_ok=True)
                
                # Create formatted DataFrame
                likely_users_formatted = []
                for idx, (user, prediction_score) in enumerate(item_predictions.items()):
                    confidence = get_prediction_confidence(prediction_score)
                    likely_users_formatted.append({
                        'Rank': idx + 1,
                        'User': user,
                        'Prediction Score': f"{prediction_score:.3f}",
                        'Confidence': confidence,
                        'Analysis Type': 'Reconstructed Matrix Predictions',
                        'Source': 'User Provided Dual Matrix'
                    })
                
                likely_users_df = pd.DataFrame(likely_users_formatted)
                likely_users_csv_path = downloads_path / f"ItemPredictions_{target_item}_LikelyUsers_{timestamp}.csv"
                likely_users_df.to_csv(likely_users_csv_path, index=False)
                print(f"\n💾 Results saved: {likely_users_csv_path}")
                
            elif choice == '3':
                # User similarity search using NORMALIZED matrix
                users = list(normalized_df.index)
                print(f"\n⚖️  SIMILAR USERS (Using Normalized Matrix)")
                print("="*60)
                print(f"👥 Available Users: {len(users)}")
                print(f"💡 Examples: {', '.join([str(u) for u in users[:5]])}")
                
                target_user = input(f"\n🎯 Enter USER to find similar users: ").strip()
                
                if target_user not in users:
                    # Try to find exact match by converting types
                    target_user_matches = [u for u in users if str(u) == target_user]
                    if target_user_matches:
                        target_user = target_user_matches[0]
                    else:
                        print(f"❌ User '{target_user}' not found in normalized matrix.")
                        continue
                
                # Get top 50 similar users
                user_similarities = user_similarity_df[target_user].drop(target_user).sort_values(ascending=False).head(50)
                
                print(f"\n⚖️  TOP 50 USERS SIMILAR TO '{target_user}'")
                print("   (Based on Normalized Matrix - Fair Scale Comparison)")
                print("-" * 80)
                print(f"{'Rank':<5} {'Similar User':<40} {'Similarity':<12} {'Category':<15}")
                print("-" * 80)
                
                for idx, (similar_user, similarity) in enumerate(user_similarities.items()):
                    category = get_similarity_category(similarity)
                    print(f"{idx+1:<5} {str(similar_user)[:39]:<40} {similarity:>8.3f} {'':>4} {category:<15}")
                
                # Save results
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
                downloads_path.mkdir(parents=True, exist_ok=True)
                
                # Create formatted DataFrame
                similar_users_formatted = []
                for idx, (similar_user, similarity) in enumerate(user_similarities.items()):
                    category = get_similarity_category(similarity)
                    similar_users_formatted.append({
                        'Rank': idx + 1,
                        'Similar User': similar_user,
                        'Similarity': f"{similarity:.3f}",
                        'Category': category,
                        'Analysis Type': 'Normalized Matrix Similarities',
                        'Source': 'User Provided Dual Matrix'
                    })
                
                similar_users_df = pd.DataFrame(similar_users_formatted)
                user_csv_path = downloads_path / f"UserSimilarities_{target_user}_SimilarUsers_{timestamp}.csv"
                similar_users_df.to_csv(user_csv_path, index=False)
                print(f"\n💾 Results saved: {user_csv_path}")
                
            elif choice == '4':
                # Item similarity search using NORMALIZED matrix
                items = list(normalized_df.columns)
                print(f"\n⚖️  SIMILAR ITEMS (Using Normalized Matrix)")
                print("="*60)
                print(f"🛍️ Available Items: {len(items)}")
                print(f"💡 Examples: {', '.join([str(i) for i in items[:5]])}")
                
                target_item = input(f"\n🎯 Enter ITEM to find similar items: ").strip()
                
                if target_item not in items:
                    # Try to find exact match by converting types
                    target_item_matches = [i for i in items if str(i) == target_item]
                    if target_item_matches:
                        target_item = target_item_matches[0]
                    else:
                        print(f"❌ Item '{target_item}' not found in normalized matrix.")
                        continue
                
                # Get top 50 similar items
                item_similarities = item_similarity_df[target_item].drop(target_item).sort_values(ascending=False).head(50)
                
                print(f"\n⚖️  TOP 50 ITEMS SIMILAR TO '{target_item}'")
                print("   (Based on Normalized Matrix - Fair Scale Comparison)")
                print("-" * 90)
                print(f"{'Rank':<5} {'Similar Item':<50} {'Similarity':<12} {'Category':<15}")
                print("-" * 90)
                
                for idx, (similar_item, similarity) in enumerate(item_similarities.items()):
                    category = get_similarity_category(similarity)
                    print(f"{idx+1:<5} {str(similar_item)[:49]:<50} {similarity:>8.3f} {'':>4} {category:<15}")
                
                # Save results
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
                downloads_path.mkdir(parents=True, exist_ok=True)
                
                # Create formatted DataFrame
                similar_items_formatted = []
                for idx, (similar_item, similarity) in enumerate(item_similarities.items()):
                    category = get_similarity_category(similarity)
                    similar_items_formatted.append({
                        'Rank': idx + 1,
                        'Similar Item': similar_item,
                        'Similarity': f"{similarity:.3f}",
                        'Category': category,
                        'Analysis Type': 'Normalized Matrix Similarities',
                        'Source': 'User Provided Dual Matrix'
                    })
                
                similar_items_df = pd.DataFrame(similar_items_formatted)
                item_csv_path = downloads_path / f"ItemSimilarities_{target_item}_SimilarItems_{timestamp}.csv"
                similar_items_df.to_csv(item_csv_path, index=False)
                print(f"\n💾 Results saved: {item_csv_path}")
                
            elif choice == '5':
                # Batch processing - Generate all 4 comprehensive files
                print(f"\n📊 BATCH ANALYSIS - GENERATING COMPREHENSIVE REPORTS")
                print("="*70)
                print("🚀 This will generate 4 comprehensive CSV files:")
                print("   1️⃣ User Predictions (All users → Top 25 predicted items)")
                print("   2️⃣ Item Predictions (All items → Top 25 target users)")
                print("   3️⃣ User Similarities (All users → Top 25 similar users)")
                print("   4️⃣ Item Similarities (All items → Top 25 similar items)")
                print()
                
                proceed = input("🤔 This may take a few minutes. Continue? (y/n): ").strip().lower()
                if proceed != 'y':
                    continue
                
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
                downloads_path.mkdir(parents=True, exist_ok=True)
                
                print(f"\n⏳ Processing batch analysis...")
                
                # File 1: User Predictions (All users → Top 25 predicted items)
                print(f"📋 1/4 Generating User Predictions (Reconstructed Matrix)...")
                user_predictions_batch = []
                users = list(reconstructed_df.index)
                
                for i, user in enumerate(users):
                    if (i + 1) % 10 == 0:
                        print(f"   Progress: {i+1}/{len(users)} users processed...")
                    
                    user_predictions = reconstructed_df.loc[user].sort_values(ascending=False).head(25)
                    
                    for rank, (item, score) in enumerate(user_predictions.items()):
                        confidence = get_prediction_confidence(score)
                        user_predictions_batch.append({
                            'User': user,
                            'Rank': rank + 1,
                            'Predicted_Item': item,
                            'Prediction_Score': f"{score:.3f}",
                            'Confidence': confidence,
                            'Analysis_Type': 'Reconstructed Matrix Predictions'
                        })
                
                user_predictions_df = pd.DataFrame(user_predictions_batch)
                user_pred_path = downloads_path / f"BATCH_UserPredictions_AllUsers_Top25Items_{timestamp}.csv"
                user_predictions_df.to_csv(user_pred_path, index=False)
                print(f"   ✅ Saved: {user_pred_path}")
                
                # File 2: Item Predictions (All items → Top 25 target users)
                print(f"📋 2/4 Generating Item Predictions (Reconstructed Matrix)...")
                item_predictions_batch = []
                items = list(reconstructed_df.columns)
                
                for i, item in enumerate(items):
                    if (i + 1) % 20 == 0:
                        print(f"   Progress: {i+1}/{len(items)} items processed...")
                    
                    item_predictions = reconstructed_df[item].sort_values(ascending=False).head(25)
                    
                    for rank, (user, score) in enumerate(item_predictions.items()):
                        confidence = get_prediction_confidence(score)
                        item_predictions_batch.append({
                            'Item': item,
                            'Rank': rank + 1,
                            'Target_User': user,
                            'Prediction_Score': f"{score:.3f}",
                            'Confidence': confidence,
                            'Analysis_Type': 'Reconstructed Matrix Predictions'
                        })
                
                item_predictions_df = pd.DataFrame(item_predictions_batch)
                item_pred_path = downloads_path / f"BATCH_ItemPredictions_AllItems_Top25Users_{timestamp}.csv"
                item_predictions_df.to_csv(item_pred_path, index=False)
                print(f"   ✅ Saved: {item_pred_path}")
                
                # File 3: User Similarities (All users → Top 25 similar users)
                print(f"📋 3/4 Generating User Similarities (Normalized Matrix)...")
                user_similarities_batch = []
                
                for i, user in enumerate(users):
                    if (i + 1) % 10 == 0:
                        print(f"   Progress: {i+1}/{len(users)} users processed...")
                    
                    user_similarities = user_similarity_df[user].drop(user).sort_values(ascending=False).head(25)
                    
                    for rank, (similar_user, similarity) in enumerate(user_similarities.items()):
                        category = get_similarity_category(similarity)
                        user_similarities_batch.append({
                            'User': user,
                            'Rank': rank + 1,
                            'Similar_User': similar_user,
                            'Similarity_Score': f"{similarity:.3f}",
                            'Category': category,
                            'Analysis_Type': 'Normalized Matrix Similarities'
                        })
                
                user_similarities_df = pd.DataFrame(user_similarities_batch)
                user_sim_path = downloads_path / f"BATCH_UserSimilarities_AllUsers_Top25Similar_{timestamp}.csv"
                user_similarities_df.to_csv(user_sim_path, index=False)
                print(f"   ✅ Saved: {user_sim_path}")
                
                # File 4: Item Similarities (All items → Top 25 similar items)
                print(f"📋 4/4 Generating Item Similarities (Normalized Matrix)...")
                item_similarities_batch = []
                
                for i, item in enumerate(items):
                    if (i + 1) % 20 == 0:
                        print(f"   Progress: {i+1}/{len(items)} items processed...")
                    
                    item_similarities = item_similarity_df[item].drop(item).sort_values(ascending=False).head(25)
                    
                    for rank, (similar_item, similarity) in enumerate(item_similarities.items()):
                        category = get_similarity_category(similarity)
                        item_similarities_batch.append({
                            'Item': item,
                            'Rank': rank + 1,
                            'Similar_Item': similar_item,
                            'Similarity_Score': f"{similarity:.3f}",
                            'Category': category,
                            'Analysis_Type': 'Normalized Matrix Similarities'
                        })
                
                item_similarities_df = pd.DataFrame(item_similarities_batch)
                item_sim_path = downloads_path / f"BATCH_ItemSimilarities_AllItems_Top25Similar_{timestamp}.csv"
                item_similarities_df.to_csv(item_sim_path, index=False)
                print(f"   ✅ Saved: {item_sim_path}")
                
                print(f"\n🎉 BATCH ANALYSIS COMPLETE!")
                print("="*50)
                print(f"📊 4 comprehensive files generated:")
                print(f"   1️⃣ User Predictions: {user_pred_path.name}")
                print(f"   2️⃣ Item Predictions: {item_pred_path.name}")
                print(f"   3️⃣ User Similarities: {user_sim_path.name}")
                print(f"   4️⃣ Item Similarities: {item_sim_path.name}")
                print(f"📁 Location: {downloads_path}")
                print(f"📈 Total records: {len(user_predictions_batch) + len(item_predictions_batch) + len(user_similarities_batch) + len(item_similarities_batch):,}")
                
            else:
                print("❌ Invalid choice. Please select 1, 2, 3, 4, 5, or q.")
        
    except Exception as e:
        print(f"❌ Error processing matrix file: {e}")
        import traceback
        traceback.print_exc()

# Main function
def main():
    """
    Main entry point with choice between existing flow and user-provided matrix
    """
    print("🚀 COLLABORATIVE FILTERING ANALYSIS SYSTEM")
    print("="*60)
    print("Choose your analysis approach:")
    print()
    print("   1. 🔄 Standard Flow (Process dataset with multiple CF methods)")
    print("      ➤ Load data (CSV/Excel)")
    print("      ➤ Choose collaborative filtering methods")
    print("      ➤ Generate similarity matrices")
    print("      ➤ Interactive recommendations with normalized/predicted options")
    print()
    print("   2. 📊 User-Provided Matrix (Analyze your own similarity matrix)")
    print("      ➤ Upload TWO pre-computed matrices (CSV/Excel): Reconstructed + Normalized")
    print("      ➤ Reconstructed matrix: For predictions & recommendations")
    print("      ➤ Normalized matrix: For fair similarity comparisons")
    print("      ➤ Get top 50 predictions/similarities with dual analysis approach")
    print()
    
    flow_choice = input("Choose analysis approach (1 or 2): ").strip()
    
    if flow_choice == "2":
        # User-provided matrix flow
        user_provided_matrix_analysis()
        return
    
    # Standard flow continues below...
    # Prompt user for the data file path (Excel or CSV)
    print("\n🔄 COLLABORATIVE FILTERING DATA LOADER")
    print("="*50)
    print("Supported file formats:")
    print("  • Excel files: .xlsx, .xls")
    print("  • CSV files: .csv (comma, semicolon, or tab delimited)")
    print()
    
    # Option to create sample data
    print("Options:")
    print("1. Load existing data file (Excel/CSV)")
    print("2. Create sample CSV data for testing")
    print("3. Process ACR Growth MoM data (Excel with Export1/Export2 sheets)")
    
    choice = input("Choose option (1, 2, or 3): ").strip()
    
    if choice == "3":
        # ACR Growth MoM processing
        print("\n📈 ACR GROWTH MoM DATA PROCESSING")
        print("="*50)
        print("This option processes Excel files with two sheets:")
        print("  • Export1: Current period ACR data")
        print("  • Export2: Previous period ACR data") 
        print("  • Calculates MoM Growth: (Export2_ACR - Export1_ACR) / Export1_ACR")
        print()
        
        file_path = input("Enter path to Excel file with Export1/Export2 sheets: ").strip()
        
        # Optional customization
        customize = input("Customize sheet/column names? (y/n, default: n): ").lower().strip()
        
        if customize == 'y':
            sheet1_name = input("Export1 sheet name (default: Export1): ").strip() or "Export1"
            sheet2_name = input("Export2 sheet name (default: Export2): ").strip() or "Export2"
            helper_col = input("Helper column name (default: Helper): ").strip() or "Helper"
            acr_col1 = input("ACR column in Export1 (default: ACR): ").strip() or "ACR"
            acr_col2 = input("ACR column in Export2 (default: ACR): ").strip() or "ACR"
        else:
            sheet1_name, sheet2_name = "Export1", "Export2"
            helper_col = "Helper"
            acr_col1 = acr_col2 = "ACR"
        
        # Process ACR Growth MoM data
        data = process_acr_growth_mom(
            file_path=file_path,
            sheet1_name=sheet1_name,
            sheet2_name=sheet2_name,
            helper_col=helper_col,
            acr_col_export1=acr_col1,
            acr_col_export2=acr_col2
        )
        
        if data is None:
            print("❌ Failed to process ACR Growth MoM data")
            return
        
        print("\n✅ ACR Growth MoM data processed successfully!")
        print("🔄 Proceeding with collaborative filtering...")
        
        # Set up columns for collaborative filtering
        print(f"\nAvailable columns: {list(data.columns)}")
        print("\n💡 Note: The 'MoMGrowth' column contains the calculated growth percentages")
        print("   and can be used as the 'value' column for collaborative filtering.")
        
        # Don't auto-assign columns - let user follow standard flow
    
    elif choice == "2":
        # Create sample data
        print("\n🔧 Creating sample CSV data...")
        sample_path = os.path.join(os.getcwd(), "sample_collaborative_data.csv")
        created_file = create_sample_csv(sample_path)
        
        if created_file:
            print(f"\n✅ Sample data created at: {created_file}")
            use_sample = input("Use this sample data? (y/n): ").lower().strip()
            if use_sample == 'y':
                file_path = created_file
                data = None  # Will be loaded below
            else:
                print("Please provide your own data file path:")
                file_path = input("Enter the full path to your data file: ").strip()
                data = None
        else:
            print("Failed to create sample data. Please provide your own file.")
            file_path = input("Enter the full path to your data file: ").strip()
            data = None
    else:
        file_path = input("Enter the full path to your data file: ").strip()
        data = None
    
    # Remove quotes if user copied path with quotes
    file_path = file_path.strip('"\'')
    
    if not os.path.isfile(file_path):
        print(f"❌ Error: File not found at {file_path}")
        print("Please check the file path and try again.")
        return

    # Step 1: Load the data (Excel or CSV) - if not already loaded from ACR processing
    if data is None:
        data = read_data_file(file_path)
        if data is None:
            return

    # Step 1.5: Filter data (exclude unwanted values)
    exclusions = get_exclusion_filters(data)
    if exclusions:
        data = filter_data(data, exclusions)

    # Display available columns
    print("\nAvailable columns in your data file:")
    for i, col in enumerate(data.columns):
        print(f"{i+1}. {col}")
    
    # Step 1: Select collaborative filtering methods
    selected_methods, als_config = select_collaborative_filtering_methods()
    
    # Step 2: Configure columns for selected methods
    print("\n" + "="*60)
    print("📋 COLUMN CONFIGURATION")
    print("="*60)
    
    # Standard column configuration for all methods
    print("\nColumn Configuration Options:")
    print("1. Use same columns for all selected methods (Quick setup)")
    print("2. Choose different columns for each selected method (Advanced setup)")
    
    config_choice = input("Choose configuration (1 or 2): ").strip()
    
    columns_config = {}
    
    if config_choice == "1":
        # Quick setup - same columns for all methods
        print("\n=== QUICK SETUP: Same columns for all selected methods ===")
        try:
            user_col_idx = int(input("User/Client column (e.g., 1): ")) - 1
            item_col_idx = int(input("Item/Product column (e.g., 2): ")) - 1
            value_col_idx = int(input("Value column (e.g., 3): ")) - 1
            
            user_col = data.columns[user_col_idx]
            item_col = data.columns[item_col_idx]
            user_col = data.columns[user_col_idx]
            item_col = data.columns[item_col_idx]
            value_col = data.columns[value_col_idx]
            
            # Apply same columns to all selected methods
            for method_key in selected_methods.keys():
                columns_config[method_key] = {
                    'user': user_col, 
                    'item': item_col, 
                    'value': value_col
                }
            
            print(f"\nUsing columns for ALL selected methods: User={user_col}, Item={item_col}, Value={value_col}")
            
        except (ValueError, IndexError):
            print("Invalid column selection. Please try again.")
            return
    
    elif config_choice == "2":
        # Advanced setup - different columns for each method
        print("\n=== ADVANCED SETUP: Different columns for each selected method ===")
        
        for method_key, method_info in selected_methods.items():
            print(f"\n--- {method_info['name']} ---")
            print(f"📝 {method_info['description']}")
            
            try:
                print("Select columns for this method:")
                user_col_idx = int(input(f"  User/Client column (e.g., 1): ")) - 1
                item_col_idx = int(input(f"  Item/Product column (e.g., 2): ")) - 1  
                value_col_idx = int(input(f"  Value column (e.g., 3): ")) - 1
                
                user_col = data.columns[user_col_idx]
                item_col = data.columns[item_col_idx]
                value_col = data.columns[value_col_idx]
                
                columns_config[method_key] = {
                    'user': user_col, 
                    'item': item_col, 
                    'value': value_col
                }
                
                print(f"  ✅ {method_info['name']}: User={user_col}, Item={item_col}, Value={value_col}")
                
            except (ValueError, IndexError):
                print(f"  ❌ Invalid selection for {method_info['name']}. Please try again.")
                return
    
    else:
        print("❌ Invalid configuration choice. Please try again.")
        return
        
        if not columns_config:
            print("No methods configured. Exiting.")
            return
        
        print(f"\n✅ Configured {len(columns_config)} collaborative filtering method(s)")
    
    # For backward compatibility, set default columns from first configured method
    if 'user_based' in columns_config:
        default_config = columns_config['user_based']
    elif 'item_based' in columns_config:
        default_config = columns_config['item_based']
    else:
        default_config = list(columns_config.values())[0]
    
    user_col = default_config['user']
    item_col = default_config['item'] 
    value_col = default_config['value']

    # Step 3-6: Execute configured collaborative filtering methods
    results = {}  # Store results from different methods
    
    print("\n" + "="*60)
    print("🚀 EXECUTING COLLABORATIVE FILTERING METHODS")
    print("="*60)
    
    for method_key, config in columns_config.items():
        method_user_col = config['user']
        method_item_col = config['item']
        method_value_col = config['value']
        
        method_name = {
            'user_based': 'User-Based Collaborative Filtering',
            'item_based': 'Item-Based Collaborative Filtering',
            'matrix_factorization': 'Matrix Factorization',
            'matrix_factorization_svd': 'Matrix Factorization (SVD)',
            'matrix_factorization_als': 'Matrix Factorization (ALS)'
        }[method_key]
        
        print(f"\n🔄 Processing {method_name}...")
        print(f"   Using columns: User={method_user_col}, Item={method_item_col}, Value={method_value_col}")
        
        # Step 2: Identify users and items for this method
        method_users, method_items = identify_users_items(data, method_user_col, method_item_col, method_value_col)
        if method_users is None or method_items is None:
            print(f"   ❌ Failed to identify users/items for {method_name}. Skipping.")
            continue
        
        # Step 3: Build the interaction matrix for this method
        method_interaction_matrix = build_interaction_matrix(data, method_user_col, method_item_col, method_value_col)
        if method_interaction_matrix is None:
            print(f"   ❌ Failed to create interaction matrix for {method_name}. Skipping.")
            continue
        
        # Check if matrix has sufficient data
        if method_interaction_matrix.shape[0] < 2 or method_interaction_matrix.shape[1] < 2:
            print(f"   ❌ Insufficient data for {method_name} (need at least 2 users and 2 items). Skipping.")
            continue
        
        # Step 4: Normalize the data for this method (means computed over observed entries)
        method_normalized_matrix = normalize_matrix(method_interaction_matrix)
        method_user_means = compute_row_means_observed(method_interaction_matrix)

        # Step 4.5: Ensure dimension consistency for ALS methods
        if method_key == 'matrix_factorization_als':
            print(f"\n🔧 PREPARING MATRICES FOR DIMENSION CONSISTENCY...")
            method_interaction_matrix, method_normalized_matrix = ensure_matrix_dimension_consistency(
                method_interaction_matrix, method_normalized_matrix, method_key
            )

        # Step 5: Execute collaborative filtering for this method
        method_user_similarity = None
        method_item_similarity = None
        method_user_factors = None
        method_item_factors = None

        if method_key == 'user_based':
            method_user_similarity = user_based_cf(method_normalized_matrix)
            print(f"   ✅ User-based similarity computed: {method_user_similarity.shape}")

        elif method_key == 'item_based':
            method_item_similarity = item_based_cf(method_normalized_matrix)
            print(f"   ✅ Item-based similarity computed: {method_item_similarity.shape}")

        elif method_key == 'matrix_factorization_svd':
            method_user_factors, method_item_factors = matrix_factorization_svd(method_normalized_matrix)
            if method_user_factors is not None and method_item_factors is not None:
                # Calculate similarities from factorized matrices
                method_user_similarity = cosine_similarity(method_user_factors)
                method_item_similarity = cosine_similarity(method_item_factors)
                print(f"   ✅ SVD factorization similarities computed")
            else:
                print(f"   ❌ SVD factorization failed for {method_name}")
                continue

        elif method_key == 'matrix_factorization_als':
            # Use configured ALS parameters with dimension consistency
            if als_config:
                # For ALS, use the original non-negative interaction matrix (no mean-centering)
                als_result = matrix_factorization_als(
                    method_interaction_matrix,
                    factors=als_config['factors'],
                    iterations=als_config['iterations'],
                    regularization=als_config['regularization'],
                    enable_preprocessing=False,  # Already preprocessed for consistency
                    original_matrix=method_interaction_matrix,  # Pass original for reference
                    use_confidence=als_config.get('use_confidence', False),
                    alpha=als_config.get('alpha', 40)
                )
            else:
                # Fallback to defaults if no config provided
                als_result = matrix_factorization_als(
                    method_interaction_matrix,
                    enable_preprocessing=False,  # Already preprocessed for consistency
                    original_matrix=method_interaction_matrix,  # Pass original for reference
                    use_confidence=False,
                    alpha=40
                )

            if als_result[0] is not None:  # Check if ALS succeeded
                method_user_similarity, method_item_similarity, method_user_factors, method_item_factors = als_result
                print(f"   ✅ ALS factorization similarities computed with preprocessing")
            else:
                print(f"   ❌ ALS factorization failed for {method_name}")
                continue

        # Get the actual labels that correspond to the similarity matrices
        method_actual_users = list(method_interaction_matrix.index)
        method_actual_items = list(method_interaction_matrix.columns)
        
        # Store results for this method
        method_name_from_config = selected_methods[method_key]['name']
        results[method_key] = {
            'method_name': method_name_from_config,
            'config': config,
            'users': method_users,
            'items': method_items,
            'interaction_matrix': method_interaction_matrix,
            'normalized_matrix': method_normalized_matrix,
            'user_means': method_user_means,
            'user_similarity': method_user_similarity,
            'item_similarity': method_item_similarity,
            'user_factors': method_user_factors,
            'item_factors': method_item_factors,
            'actual_users': method_actual_users,
            'actual_items': method_actual_items
        }
        
        print(f"   📊 Matrix dimensions - Users: {len(method_actual_users)}, Items: {len(method_actual_items)}")
    
    if not results:
        print("\n❌ No collaborative filtering methods were successfully executed. Exiting.")
        return
    
    print(f"\n✅ Successfully executed {len(results)} collaborative filtering method(s)")
    
    # Verify matrix dimension consistency
    verify_matrix_dimension_consistency(results)
    
    # For backward compatibility and visualization, use the first successful method's data
    primary_method = list(results.keys())[0]
    primary_result = results[primary_method]
    
    interaction_matrix = primary_result['interaction_matrix']
    normalized_matrix = primary_result['normalized_matrix']
    user_similarity = primary_result['user_similarity']
    item_similarity = primary_result['item_similarity']
    actual_users = primary_result['actual_users']
    actual_items = primary_result['actual_items']
    users = primary_result['users']
    items = primary_result['items']
    
    print(f"\n📈 Using {primary_result['method_name']} for primary visualizations and exports")

    # Step 6: Calculate similarity scores
    similarity_matrix = calculate_similarity(normalized_matrix, method="cosine")

    # Step 7: Extract trends (using primary method)
    if item_similarity is not None:
        trends = extract_trends(item_similarity, actual_items)
        print("Trends:", trends)

    # Step 8: Visualize & interpret
    try:
        print("\n" + "="*60)
        print("� GENERATING VISUALIZATIONS AND REPORTS")
        print("="*60)
        
        # Process each method's results for comprehensive reporting
        all_method_results = {}
        
        for method_key, result in results.items():
            method_name = result['method_name']
            print(f"\n🔄 Processing {method_name} results...")
            
            # Generate both normalized and predicted similarities
            both_similarities = generate_both_similarity_types(result, method_name, method_key)
            
            all_method_results[method_key] = {
                'method_name': method_name,
                'user_pairs_df': both_similarities['normalized']['user_pairs_df'],  # Default to normalized
                'item_pairs_df': both_similarities['normalized']['item_pairs_df'],  # Default to normalized
                'predicted_user_pairs_df': both_similarities['predicted']['user_pairs_df'],  # New: predicted
                'predicted_item_pairs_df': both_similarities['predicted']['item_pairs_df'],  # New: predicted
                'user_similarity': both_similarities['normalized']['user_similarity'],
                'item_similarity': both_similarities['normalized']['item_similarity'], 
                'predicted_user_similarity': both_similarities['predicted']['user_similarity'],  # New: predicted
                'predicted_item_similarity': both_similarities['predicted']['item_similarity'],  # New: predicted
                'config': result['config'],
                'users': result['users'],
                'items': result['items']
            }
        
        # Generate visualizations for primary method
        print(f"\n🎨 GENERATING VISUALIZATIONS FOR PRIMARY METHOD: {primary_result['method_name']}")
        
        if user_similarity is not None:
            print("   🔵 Creating user similarity heatmap...")
            visualize_similarity(user_similarity, actual_users, 
                               title=f"User Similarity Heatmap - {primary_result['method_name']}")
        
        if item_similarity is not None:
            print("   🔶 Creating item similarity heatmap...")
            visualize_similarity(item_similarity, actual_items, 
                               title=f"Item Similarity Heatmap - {primary_result['method_name']}")
            
            print("   🌐 Creating network graph...")
            visualize_network(item_similarity, actual_items, threshold=0.5)
        
        # Export comprehensive multi-method similarity reports
        downloads_path = r"C:\Users\pramadasan\Downloads\CollaborativeFilter\Reports"
        
        print("\n💾 EXPORTING MULTI-METHOD SIMILARITY REPORTS...")
        
        # Create directory if it doesn't exist
        os.makedirs(downloads_path, exist_ok=True)
        
        # Check if downloads folder exists
        if not os.path.exists(downloads_path):
            print(f"Downloads folder not found: {downloads_path}")
            downloads_path = "."  # Use current directory as fallback
            print(f"Using current directory instead: {os.getcwd()}")
        
        # Ask user for export format preference
        print("\n📊 Choose export format:")
        print("   1. CSV files (recommended - smaller file size, faster)")
        print("   2. Excel files (single file with multiple sheets)")
        print("   3. Both formats")
        
        while True:
            try:
                format_choice = input("Enter your choice (1/2/3): ").strip()
                if format_choice in ['1', '2', '3']:
                    break
                else:
                    print("Please enter 1, 2, or 3")
            except:
                format_choice = '1'  # Default to CSV
                print("Using default: CSV format")
                break
        
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        # Create reports based on user choice
        if format_choice in ['1', '3']:  # CSV format
            print("   📊 Creating comprehensive multi-method CSV report...")
            create_multi_method_csv_report(all_method_results, downloads_path)
        
        if format_choice in ['2', '3']:  # Excel format
            multi_method_file = os.path.join(downloads_path, f"Multi_Method_Collaborative_Filtering_{timestamp}.xlsx")
            print("   📊 Creating comprehensive multi-method Excel report...")
            create_multi_method_excel_report(all_method_results, multi_method_file)
        
        # Also create individual method reports
        individual_files = []
        for method_key, method_result in all_method_results.items():
            method_name_clean = method_result['method_name'].replace(' ', '_').replace('-', '_')
            
            if method_result['user_pairs_df'] is not None or method_result['item_pairs_df'] is not None:
                print(f"   📄 Creating {method_result['method_name']} detailed report...")
                
                # Initialize variables
                csv_files = None
                excel_file = None
                
                if format_choice in ['1', '3']:  # CSV format
                    csv_files = create_enhanced_comprehensive_csv_report(
                        method_result['user_pairs_df'], method_result['item_pairs_df'],
                        method_result.get('predicted_user_pairs_df'), method_result.get('predicted_item_pairs_df'),
                        None, None, downloads_path, f"_{method_name_clean}"
                    )
                    if csv_files:
                        individual_files.extend(csv_files)
                
                if format_choice in ['2', '3']:  # Excel format
                    method_file = os.path.join(downloads_path, f"{method_name_clean}_{timestamp}.xlsx")
                    excel_file = create_comprehensive_excel_report(
                        method_result['user_pairs_df'], method_result['item_pairs_df'], 
                        user_summary={'users': method_result['users']}, 
                        item_summary={'items': method_result['items']},
                        downloads_path=downloads_path,
                        filename_suffix=f"_{method_name_clean}"
                    )
                    
                    if excel_file:
                        individual_files.append(excel_file)
        
        # Report completion
        print(f"\n🎉 SUCCESS! All reports saved to: {downloads_path}")
        
        if format_choice in ['1', '3']:
            print(f"� CSV Reports: Multiple space-efficient CSV files created")
        if format_choice in ['2', '3']:
            print(f"📈 Excel Report: {os.path.basename(multi_method_file) if 'multi_method_file' in locals() else 'Excel files created'}")
        
        if individual_files:
            print("📁 Individual Method Reports:")
            for file in individual_files[:5]:  # Show first 5 files to avoid clutter
                print(f"   • {os.path.basename(file)}")
            if len(individual_files) > 5:
                print(f"   ... and {len(individual_files) - 5} more files")
        
        print(f"\n📋 SUMMARY:")
        print(f"   • Processed {len(results)} collaborative filtering method(s)")
        
        format_desc = ""
        if format_choice == '1':
            format_desc = "CSV files (space-efficient)"
        elif format_choice == '2':
            format_desc = "Excel files (multi-sheet)"
        else:
            format_desc = "Both CSV and Excel formats"
        
        total_reports = len(individual_files) + (1 if format_choice in ['2', '3'] else 0)
        print(f"   • Generated reports in {format_desc}")
        print(f"   • Total files created: {len(individual_files) + (1 if format_choice == '1' else 2 if format_choice == '3' else 1)}")
        print(f"   • All files saved to: {downloads_path}")
        
        if format_choice == '1':
            print(f"   💾 CSV format used for smaller file sizes and faster loading")
        
    except Exception as e:
        print(f"Visualization/Export error: {e}")
        print("Data processed successfully. Visualization/Export skipped due to error.")
        import traceback
        traceback.print_exc()
    
    # Export User-Item Matrices as CSV files
    try:
        print(f"\n🤔 Would you like to export the complete user-item matrices as CSV files?")
        print("   This will create downloadable CSV files showing the full user×item matrix with values")
        print("   (like a heatmap with all values visible)")
        export_choice = input("Export matrices? (y/n, default: y): ").strip().lower()
        
        if export_choice != 'n':
            # Add diagnostic information before export
            diagnose_matrix_shapes(results)
            display_normalized_values_sample(results)
            analyze_reconstructed_matrix_values(results)
            matrix_files = export_user_item_matrices_csv(results, downloads_path)  # Use 'results' instead of 'all_method_results'
            if matrix_files:
                print(f"   🎉 Successfully exported {len(matrix_files)} matrix files!")
                
                # Generate comprehensive documentation
                doc_file = generate_matrix_documentation_csv(results, matrix_files, downloads_path)
                if doc_file:
                    print(f"   📚 Documentation guide created: {os.path.basename(doc_file)}")
        else:
            print("   ⏭️  Matrix export skipped.")
            
    except Exception as e:
        print(f"Matrix export error: {e}")
        print("Continuing to interactive recommendations...")
    
    # Interactive Recommendation System
    try:
        interactive_recommendations(all_method_results, data, columns_config)
    except Exception as e:
        print(f"Interactive recommendations error: {e}")
        import traceback
        print(f"Full error details:")
        traceback.print_exc()
        print(f"\n💡 This error might be caused by mixed data types in your dataset.")
        print(f"   Try checking if your User/Item columns contain both numbers and text.")


def explain_similarity_types():
    """
    Explain when to use normalized vs reconstructed matrix similarities
    """
    print(f"\n" + "="*80)
    print("📚 SIMILARITY TYPES EXPLAINED")
    print("="*80)
    
    print("\n🔍 NORMALIZED MATRIX SIMILARITIES (Default)")
    print("─" * 50)
    print("✅ BEST FOR:")
    print("   • Finding users with similar TASTE PATTERNS")
    print("   • 'Show me users who like the same types of things I do'")
    print("   • Relative preference matching (Action > Comedy > Drama)")
    print("   • Traditional collaborative filtering approaches")
    print("")
    print("📊 HOW IT WORKS:")
    print("   • Uses mean-centered ratings: rating - user_average")
    print("   • User A: [5,4,3] → User Mean=4 → Normalized=[1,0,-1]")
    print("   • User B: [3,2,1] → User Mean=2 → Normalized=[1,0,-1]")
    print("   • Result: High similarity (same patterns)")
    print("")
    print("💡 BUSINESS QUESTIONS:")
    print("   • 'Find customers with similar preferences to recommend products'")
    print("   • 'Which users have similar browsing patterns?'")
    print("   • 'Group users by taste similarity for targeted marketing'")
    
    print("\n🎯 RECONSTRUCTED MATRIX SIMILARITIES (Alternative)")
    print("─" * 50) 
    print("✅ BEST FOR:")
    print("   • Finding users with similar PREDICTED RATINGS")
    print("   • 'Show me users who would rate items the same scores as me'")
    print("   • Absolute rating value matching (4.2, 3.1, 2.8)")
    print("   • Advanced matrix factorization insights")
    print("")
    print("📊 HOW IT WORKS:")
    print("   • Uses ALS/SVD reconstructed predictions")
    print("   • User A: Predicted ratings [4.2, 3.1, 2.8]") 
    print("   • User B: Predicted ratings [4.1, 3.0, 2.9]")
    print("   • Result: High similarity (similar predicted values)")
    print("")
    print("💡 BUSINESS QUESTIONS:")
    print("   • 'Find users who would give similar ratings to new products'")
    print("   • 'Which users have similar rating scales after model learning?'")
    print("   • 'Group users by predicted rating similarity for A/B testing'")
    
    print("\n🤔 WHEN TO USE EACH:")
    print("─" * 50)
    print("🎭 Use NORMALIZED for:")
    print("   ➤ Content recommendation systems")
    print("   ➤ Marketing campaign targeting") 
    print("   ➤ User segmentation by preferences")
    print("   ➤ 'People who liked X also liked Y' features")
    print("")
    print("🎯 Use RECONSTRUCTED for:")
    print("   ➤ Rating prediction systems")
    print("   ➤ A/B testing group formation")
    print("   ➤ Quality scoring systems")
    print("   ➤ 'Users who would rate this highly' features")
    
    input(f"\n📚 Press Enter to continue...")

def calculate_reconstructed_similarities(user_factors, item_factors, similarity_type='user'):
    """
    Calculate similarities from reconstructed matrix (ALS/SVD predictions)
    
    Args:
        user_factors: User latent factors from ALS/SVD
        item_factors: Item latent factors from ALS/SVD  
        similarity_type: 'user' or 'item'
    
    Returns:
        DataFrame with similarity pairs
    """
    try:
        # Reconstruct the full rating matrix
        reconstructed_matrix = np.dot(user_factors, item_factors.T)
        
        if similarity_type == 'user':
            # Calculate user similarities from reconstructed matrix
            similarity_matrix = cosine_similarity(reconstructed_matrix)
            
            # Convert to pairs format
            pairs = []
            n_users = similarity_matrix.shape[0]
            for i in range(n_users):
                for j in range(i+1, n_users):
                    pairs.append({
                        'Item_1': f'user_{i:05d}',  # Consistent with existing format
                        'Item_2': f'user_{j:05d}',
                        'Similarity_Score': similarity_matrix[i, j]
                    })
        
        else:  # item similarities
            # Calculate item similarities from reconstructed matrix
            similarity_matrix = cosine_similarity(reconstructed_matrix.T)
            
            # Convert to pairs format  
            pairs = []
            n_items = similarity_matrix.shape[0]
            for i in range(n_items):
                for j in range(i+1, n_items):
                    pairs.append({
                        'Item_1': f'item_{i:05d}',  # Consistent with existing format
                        'Item_2': f'item_{j:05d}',
                        'Similarity_Score': similarity_matrix[i, j]
                    })
        
        pairs_df = pd.DataFrame(pairs)
        print(f"✅ Reconstructed {similarity_type} similarities calculated: {len(pairs)} pairs")
        return pairs_df
        
    except Exception as e:
        print(f"❌ Error calculating reconstructed similarities: {e}")
        return pd.DataFrame()

def get_similarity_data(method_data, similarity_type, data_type, has_reconstructed):
    """
    Helper function to get similarity data based on type
    
    Args:
        method_data: Dictionary containing method results
        similarity_type: 'normalized' or 'reconstructed'
        data_type: 'user' or 'item'
        has_reconstructed: Boolean indicating if reconstructed data is available
    
    Returns:
        pandas.DataFrame: Similarity pairs data
    """
    if similarity_type == 'reconstructed' and has_reconstructed:
        # Use pre-computed predicted similarities
        if data_type == 'user':
            pairs_data = method_data.get('predicted_user_pairs_df')
        else:
            pairs_data = method_data.get('predicted_item_pairs_df')
            
        if pairs_data is not None:
            if isinstance(pairs_data, dict):
                return pairs_data.get('all_pairs', pd.DataFrame())
            else:
                return pairs_data
        else:
            # Fallback: calculate if not available
            print(f"🔄 Calculating {data_type} similarities from reconstructed matrix...")
            return calculate_reconstructed_similarities(
                method_data['user_factors'], 
                method_data['item_factors'], 
                data_type
            )
    else:
        # Use normalized similarities
        if data_type == 'user':
            pairs_data = method_data['user_pairs_df']
        else:
            pairs_data = method_data.get('item_pairs_df')
            
        if pairs_data is None:
            return pd.DataFrame()
            
        if isinstance(pairs_data, dict):
            return pairs_data.get('all_pairs', pd.DataFrame())
        else:
            return pairs_data

def interactive_recommendations(method_results, data, columns_config):
    """
    Interactive system to get top 50 similar users or items based on user input
    Offers both normalized-based and reconstructed-based similarities
    """
    print(f"\n" + "="*80)
    print("🎯 INTERACTIVE RECOMMENDATION SYSTEM")
    print("="*80)
    print("Get top 50 similar users or items based on your selection!")
    
    # Get the first (and likely only) method
    if not method_results:
        print("❌ No method results available for recommendations.")
        return
    
    # Use the first available method
    selected_method_key = list(method_results.keys())[0]
    method_data = method_results[selected_method_key]
    method_name = method_data['method_name']
    config = columns_config.get(selected_method_key, {})
    
    print(f"\n✅ Using method: {method_name}")
    
    # Check if we can offer reconstructed matrix similarities (for ALS/SVD methods)
    has_reconstructed = (method_data.get('user_factors') is not None and 
                        method_data.get('item_factors') is not None)
    
    # Automatically use RECONSTRUCTED (Predicted) by default when available
    if has_reconstructed:
        similarity_types = ['reconstructed']  # Use reconstructed by default
        print(f"\n✅ Detected reconstructed matrix capabilities - will use PREDICTED similarities by default:")
        print("   🎯 Predicted similarities (rating predictions) with 'Predicted_' prefix")
        print("")
        print("🔍 CHOOSE SIMILARITY TYPE")
        print("="*60)
        print("   1. Predicted Matrix Similarities (Default)")
        print("      ➤ Find users with similar PREDICTED RATINGS") 
        print("      ➤ Focuses on actual rating values (4.2, 3.1, 2.8)")
        print("      ➤ Files will have 'Predicted_' prefix")
        print("")
        print("   2. Normalized Matrix Similarities Only")
        print("      ➤ Find users with similar TASTE PATTERNS")
        print("      ➤ Focuses on relative preferences (Action > Comedy > Drama)")
        print("")
        print("   3. Both Predicted AND Normalized")
        print("      ➤ Show results from BOTH approaches side-by-side")
        print("      ➤ Compare rating predictions vs. taste patterns")
        print("      ➤ Generate files with and without 'Predicted_' prefix")
        print("")
        print("   4. Explain the differences")
        
        sim_choice = input(f"\nChoose similarity type (1/2/3/4, default: 1): ").strip()
        if sim_choice == '2':
            similarity_types = ['normalized']
            print("✅ Using normalized matrix similarities only")
        elif sim_choice == '3':
            similarity_types = ['normalized', 'reconstructed']
            print("✅ Using BOTH normalized and predicted matrices (comprehensive)")
        elif sim_choice == '4':
            explain_similarity_types()
            # After explanation, ask again
            sim_choice = input(f"\nChoose similarity type (1/2/3, default: 1): ").strip()
            if sim_choice == '2':
                similarity_types = ['normalized']
                print("✅ Using normalized matrix similarities only")
            elif sim_choice == '3':
                similarity_types = ['normalized', 'reconstructed']
                print("✅ Using BOTH normalized and predicted matrices (comprehensive)")
            else:
                similarity_types = ['reconstructed']  # Default to predicted
                print("✅ Using predicted matrix similarities (default)")
        else:
            similarity_types = ['reconstructed']  # Default to predicted
            print("✅ Using predicted matrix similarities (default)")
    else:
        similarity_types = ['normalized']  # Only normalized available
        print("✅ Using normalized matrix similarities (only type available)")
    
    
    # Display what will be used
    if len(similarity_types) == 1:
        print(f"\n✅ Using method: {method_name} with {similarity_types[0]} similarities")
    else:
        print(f"\n✅ Using method: {method_name} with {' and '.join(similarity_types)} similarities")
    
    while True:
        print(f"\n" + "="*60)
        print("🔍 WHAT WOULD YOU LIKE TO FIND?")
        print("="*60)
        print("   1. Find users similar to a specific USER")
        print("   2. Find items similar to a specific ITEM")
        print("   q. Exit recommendation system")
        
        choice = input(f"\nEnter your choice (1/2/q): ").strip().lower()
        
        if choice == 'q':
            print("👋 Exiting recommendation system. Thank you!")
            break
            
        elif choice == '1':
            # User recommendations - Handle multiple similarity types
            if method_data['user_pairs_df'] is None and not has_reconstructed:
                print("❌ No user similarity data available for this method.")
                continue
            
            # Get user input first
            user_column = config.get('user', 'User')
            try:
                # Handle mixed data types in user column by converting to strings first
                unique_users_raw = data[user_column].unique()
                unique_users = sorted([str(user) for user in unique_users_raw if pd.notna(user)])
            except Exception as e:
                print(f"⚠️  Error sorting users: {e}")
                # Fallback: just convert to list without sorting
                unique_users_raw = data[user_column].unique()
                unique_users = [str(user) for user in unique_users_raw if pd.notna(user)]
            
            print(f"\n👥 FIND SIMILAR USERS")
            print(f"Available Users (total: {len(unique_users)}):")
            print("� Enter the exact USER ID you want to find similar users for...")
            print(f"💡 Examples: {', '.join(unique_users[:5])}")
            
            target_user = input(f"\n🎯 Enter USER ID: ").strip()
            
            # Convert target_user to string and check if it exists
            target_user = str(target_user)
            if target_user not in unique_users:
                print(f"❌ User '{target_user}' not found. Available users: {len(unique_users)}")
                show_more = input("Would you like to see more user examples? (y/n): ").strip().lower()
                if show_more == 'y':
                    print("\n� More user examples:")
                    for i in range(0, min(50, len(unique_users)), 10):
                        batch = unique_users[i:i+10]
                        print(f"   {', '.join(batch)}")
                continue
            
            print(f"\n🔍 Finding recommendations for user '{target_user}'...")
            
            # Process each similarity type
            all_results = {}
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
            downloads_path.mkdir(parents=True, exist_ok=True)
            
            for sim_type in similarity_types:
                print(f"\n🔄 Processing {sim_type} similarities...")
                
                # Get user similarity data
                user_pairs_df = get_similarity_data(method_data, sim_type, 'user', has_reconstructed)
                
                if user_pairs_df.empty:
                    print(f"❌ No {sim_type} user similarity data available.")
                    continue
                
                # Get top 50 similar users
                user_similarities = get_top_similar_items(
                    user_pairs_df, target_user, top_n=50, 
                    item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'
                )
                
                # Get item recommendations
                item_recommendations = pd.DataFrame()
                item_pairs_df = get_similarity_data(method_data, sim_type, 'item', has_reconstructed)
                
                if not item_pairs_df.empty:
                    # Get items this user has interacted with (ensure type consistency)
                    item_column = config.get('item', 'Item')
                    # Convert both columns to string for consistent comparison
                    data_copy = data.copy()
                    data_copy[user_column] = data_copy[user_column].astype(str)
                    user_items = data_copy[data_copy[user_column] == target_user][item_column].unique()
                    
                    if len(user_items) > 0:
                        # Get recommended items based on user's current items
                        all_item_recommendations = []
                        for user_item in user_items[:5]:  # Top 5 user items to avoid too much processing
                            item_recs = get_top_similar_items(
                                item_pairs_df, user_item, top_n=20,
                                item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'
                            )
                            if not item_recs.empty:
                                item_recs['Source_Item'] = user_item
                                all_item_recommendations.append(item_recs)
                        
                        if all_item_recommendations:
                            item_recommendations = pd.concat(all_item_recommendations, ignore_index=True)
                            # Remove duplicates and get top 50
                            item_recommendations = item_recommendations.drop_duplicates(subset=['Similar_Item'])
                            item_recommendations = item_recommendations.nlargest(50, 'Similarity_Score').reset_index(drop=True)
                
                # Store results
                all_results[sim_type] = {
                    'user_similarities': user_similarities,
                    'item_recommendations': item_recommendations
                }
            
            # Display Results
            print(f"\n🎯 COMPREHENSIVE RECOMMENDATIONS FOR USER '{target_user}'")
            print(f"Method: {method_name}")
            print("=" * 100)
            
            # Display results for each similarity type
            for sim_type in similarity_types:
                if sim_type not in all_results:
                    continue
                    
                user_similarities = all_results[sim_type]['user_similarities']
                item_recommendations = all_results[sim_type]['item_recommendations']
                
                # Header for this similarity type
                sim_type_display = f"Predicted_{sim_type.upper()}" if sim_type == "reconstructed" else sim_type.upper()
                print(f"\n{'='*20} {sim_type_display} SIMILARITIES {'='*20}")
                
                # 1. Similar Users for this type
                if not user_similarities.empty:
                    print(f"\n👥 TOP 50 SIMILAR USERS ({sim_type_display})")
                    print("-" * 80)
                    print(f"{'Rank':<5} {'Similar User':<40} {'Similarity':<12} {'Category':<15}")
                    print("-" * 80)
                    
                    for idx, row in user_similarities.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        similar_user = row['Similar_User']
                        category = get_similarity_category(similarity)
                        print(f"{idx+1:<5} {similar_user[:39]:<40} {similarity:>8.3f} {'':>4} {category:<15}")
                else:
                    print(f"\n❌ No similar users found for '{target_user}' using {sim_type} similarities.")
                
                # 2. Recommended Items for this type
                if not item_recommendations.empty:
                    print(f"\n🛍️ TOP 50 RECOMMENDED ITEMS ({sim_type_display})")
                    print("-" * 90)
                    print(f"{'Rank':<5} {'Recommended Item':<50} {'Similarity':<12} {'Category':<15}")
                    print("-" * 90)
                    
                    for idx, row in item_recommendations.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        recommended_item = row['Similar_Item']
                        category = get_similarity_category(similarity)
                        print(f"{idx+1:<5} {recommended_item[:49]:<50} {similarity:>8.3f} {'':>4} {category:<15}")
                else:
                    print(f"\n❌ No item recommendations available for '{target_user}' using {sim_type} similarities.")
                
                # Save results for this similarity type
                # Save similar users
                if not user_similarities.empty:
                    # Create formatted DataFrame for similar users
                    similar_users_formatted = []
                    for idx, row in user_similarities.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        similar_user = row['Similar_User']
                        category = get_similarity_category(similarity)
                        similar_users_formatted.append({
                            'Rank': idx + 1,
                            'Similar User': similar_user,
                            'Similarity': f"{similarity:.3f}",
                            'Category': category,
                            'Similarity_Type': sim_type_display
                        })
                    
                    similar_users_df = pd.DataFrame(similar_users_formatted)
                    user_csv_path = downloads_path / f"User_{target_user}_{sim_type_display}_SimilarUsers_{timestamp}.csv"
                    similar_users_df.to_csv(user_csv_path, index=False)
                    print(f"\n💾 {sim_type_display} similar users saved: {user_csv_path}")
                
                # Save recommended items
                if not item_recommendations.empty:
                    # Create formatted DataFrame for recommended items
                    recommended_items_formatted = []
                    for idx, row in item_recommendations.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        recommended_item = row['Similar_Item']
                        category = get_similarity_category(similarity)
                        recommended_items_formatted.append({
                            'Rank': idx + 1,
                            'Recommended Item': recommended_item,
                            'Similarity': f"{similarity:.3f}",
                            'Category': category,
                            'Similarity_Type': sim_type_display
                        })
                    
                    recommended_items_df = pd.DataFrame(recommended_items_formatted)
                    item_csv_path = downloads_path / f"User_{target_user}_{sim_type_display}_RecommendedItems_{timestamp}.csv"
                    recommended_items_df.to_csv(item_csv_path, index=False)
                    print(f"💾 {sim_type_display} recommended items saved: {item_csv_path}")
            
            # Summary message
            if len(similarity_types) > 1:
                print(f"\n✅ Comprehensive recommendations completed using {len(similarity_types)} similarity approaches!")
                print(f"📊 Compare the results to see differences between normalized (taste patterns) and reconstructed (rating predictions) similarities.")
            else:
                print(f"\n✅ Comprehensive recommendations for user '{target_user}' completed!")
            
        elif choice == '2':
            # Item recommendations - Handle multiple similarity types
            if method_data['item_pairs_df'] is None and not has_reconstructed:
                print("❌ No item similarity data available for this method.")
                continue
            
            # Get item input first
            item_column = config.get('item', 'Item')
            try:
                # Handle mixed data types in item column by converting to strings first
                unique_items_raw = data[item_column].unique()
                unique_items = sorted([str(item) for item in unique_items_raw if pd.notna(item)])
            except Exception as e:
                print(f"⚠️  Error sorting items: {e}")
                # Fallback: just convert to list without sorting
                unique_items_raw = data[item_column].unique()
                unique_items = [str(item) for item in unique_items_raw if pd.notna(item)]
            
            print(f"\n🛍️ FIND COMPREHENSIVE ITEM RECOMMENDATIONS")
            print(f"Available Items (total: {len(unique_items)}):")
            print("📝 Enter the exact ITEM ID you want to analyze...")
            print(f"💡 Examples: {', '.join(unique_items[:3])}")
            
            target_item = input(f"\n🎯 Enter ITEM ID: ").strip()
            
            # Convert target_item to string and check if it exists
            target_item = str(target_item)
            if target_item not in unique_items:
                print(f"❌ Item '{target_item}' not found. Available items: {len(unique_items)}")
                show_more = input("Would you like to see more item examples? (y/n): ").strip().lower()
                if show_more == 'y':
                    print("\n📋 More item examples:")
                    for i in range(0, min(50, len(unique_items)), 5):
                        batch = unique_items[i:i+5]
                        print(f"   {', '.join(batch)}")
                continue
            
            print(f"\n🔍 Finding comprehensive recommendations for item '{target_item}'...")
            
            # Process each similarity type
            all_results = {}
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
            downloads_path.mkdir(parents=True, exist_ok=True)
            
            for sim_type in similarity_types:
                print(f"\n🔄 Processing {sim_type} similarities...")
                
                # Get item similarity data
                item_pairs_df = get_similarity_data(method_data, sim_type, 'item', has_reconstructed)
                
                if item_pairs_df.empty:
                    print(f"❌ No {sim_type} item similarity data available.")
                    continue
                
                # Get top 50 similar items
                item_similarities = get_top_similar_items(
                    item_pairs_df, target_item, top_n=50,
                    item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'
                )
                
                # Get user recommendations
                user_recommendations = pd.DataFrame()
                user_pairs_df = get_similarity_data(method_data, sim_type, 'user', has_reconstructed)
                
                if not user_pairs_df.empty:
                    # Get users who already like this item
                    user_column = config.get('user', 'User')
                    item_users = data[data[item_column] == target_item][user_column].unique()
                    
                    if len(item_users) > 0:
                        # Get recommended users based on similar users to existing fans
                        all_user_recommendations = []
                        for item_user in item_users[:10]:  # Top 10 current users to avoid too much processing
                            user_recs = get_top_similar_items(
                                user_pairs_df, item_user, top_n=20,
                                item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'
                            )
                            if not user_recs.empty:
                                user_recs['Source_User'] = item_user
                                all_user_recommendations.append(user_recs)
                        
                        if all_user_recommendations:
                            user_recommendations = pd.concat(all_user_recommendations, ignore_index=True)
                            # Remove duplicates and get top 50
                            user_recommendations = user_recommendations.drop_duplicates(subset=['Similar_User'])
                            user_recommendations = user_recommendations.nlargest(50, 'Similarity_Score').reset_index(drop=True)
                
                # Store results
                all_results[sim_type] = {
                    'item_similarities': item_similarities,
                    'user_recommendations': user_recommendations
                }
            
            # Display Results
            print(f"\n🎯 COMPREHENSIVE RECOMMENDATIONS FOR ITEM '{target_item}'")
            print(f"Method: {method_name}")
            print("=" * 100)
            
            # Display results for each similarity type
            for sim_type in similarity_types:
                if sim_type not in all_results:
                    continue
                    
                item_similarities = all_results[sim_type]['item_similarities']
                user_recommendations = all_results[sim_type]['user_recommendations']
                
                # Header for this similarity type
                sim_type_display = f"Predicted_{sim_type.upper()}" if sim_type == "reconstructed" else sim_type.upper()
                print(f"\n{'='*20} {sim_type_display} SIMILARITIES {'='*20}")
                
                # 1. Similar Items for this type
                if not item_similarities.empty:
                    print(f"\n🛍️ TOP 50 SIMILAR ITEMS ({sim_type_display})")
                    print("-" * 90)
                    print(f"{'Rank':<5} {'Similar Item':<50} {'Similarity':<12} {'Category':<15}")
                    print("-" * 90)
                    
                    for idx, row in item_similarities.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        similar_item = row['Similar_Item']
                        category = get_similarity_category(similarity)
                        print(f"{idx+1:<5} {similar_item[:49]:<50} {similarity:>8.3f} {'':>4} {category:<15}")
                else:
                    print(f"\n❌ No similar items found for '{target_item}' using {sim_type} similarities.")
                
                # 2. Recommended Users for this type
                if not user_recommendations.empty:
                    print(f"\n👥 TOP 50 USERS WHO MIGHT LIKE THIS ITEM ({sim_type_display})")
                    print("-" * 80)
                    print(f"{'Rank':<5} {'Potential User':<40} {'Similarity':<12} {'Category':<15}")
                    print("-" * 80)
                    
                    for idx, row in user_recommendations.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        recommended_user = row['Similar_User']
                        category = get_similarity_category(similarity)
                        print(f"{idx+1:<5} {recommended_user[:39]:<40} {similarity:>8.3f} {'':>4} {category:<15}")
                else:
                    print(f"\n❌ No user recommendations available for '{target_item}' using {sim_type} similarities.")
                
                # Save results for this similarity type
                # Save similar items
                if not item_similarities.empty:
                    # Create formatted DataFrame for similar items
                    similar_items_formatted = []
                    for idx, row in item_similarities.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        similar_item = row['Similar_Item']
                        category = get_similarity_category(similarity)
                        similar_items_formatted.append({
                            'Rank': idx + 1,
                            'Similar Item': similar_item,
                            'Similarity': f"{similarity:.3f}",
                            'Category': category,
                            'Similarity_Type': sim_type_display
                        })
                    
                    similar_items_df = pd.DataFrame(similar_items_formatted)
                    item_csv_path = downloads_path / f"Item_{target_item}_{sim_type_display}_SimilarItems_{timestamp}.csv"
                    similar_items_df.to_csv(item_csv_path, index=False)
                    print(f"\n💾 {sim_type_display} similar items saved: {item_csv_path}")
                
                # Save recommended users
                if not user_recommendations.empty:
                    # Create formatted DataFrame for recommended users
                    recommended_users_formatted = []
                    for idx, row in user_recommendations.head(50).iterrows():
                        similarity = row['Similarity_Score']
                        recommended_user = row['Similar_User']
                        category = get_similarity_category(similarity)
                        recommended_users_formatted.append({
                            'Rank': idx + 1,
                            'Potential User': recommended_user,
                            'Similarity': f"{similarity:.3f}",
                            'Category': category,
                            'Similarity_Type': sim_type_display
                        })
                    
                    recommended_users_df = pd.DataFrame(recommended_users_formatted)
                    user_csv_path = downloads_path / f"Item_{target_item}_{sim_type_display}_PotentialUsers_{timestamp}.csv"
                    recommended_users_df.to_csv(user_csv_path, index=False)
                    print(f"💾 {sim_type_display} potential users saved: {user_csv_path}")
            
            # Summary message
            if len(similarity_types) > 1:
                print(f"\n✅ Comprehensive recommendations completed using {len(similarity_types)} similarity approaches!")
                print(f"📊 Compare the results to see differences between normalized (taste patterns) and reconstructed (rating predictions) similarities.")
            else:
                print(f"\n✅ Comprehensive recommendations for item '{target_item}' completed!")
        
        else:
            print("❌ Invalid choice. Please select 1, 2, or q.")
            continue
        
        # Ask if user wants to continue
        print(f"\n" + "="*60)
        continue_choice = input(f"🔄 Would you like to find more similarities? (y/n): ").strip().lower()
        if continue_choice != 'y':
            print("👋 Exiting recommendation system. Thank you!")
            break


def get_top_similar_items(similarity_df, target_item, top_n=50, item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'):
    """
    Get top N most similar items for a given target item from similarity DataFrame
    """
    try:
        # Check if DataFrame is empty
        if similarity_df.empty:
            print(f"❌ Empty similarity DataFrame provided.")
            return pd.DataFrame()
        
        # Check if required columns exist
        required_cols = [item1_col, item2_col, similarity_col]
        missing_cols = [col for col in required_cols if col not in similarity_df.columns]
        if missing_cols:
            print(f"❌ Missing columns in similarity DataFrame: {missing_cols}")
            print(f"Available columns: {list(similarity_df.columns)}")
            return pd.DataFrame()
        
        # Find similarities where target_item appears in either column
        # Convert to string to avoid type comparison issues
        target_item_str = str(target_item)
        similarity_df_copy = similarity_df.copy()
        similarity_df_copy[item1_col] = similarity_df_copy[item1_col].astype(str)
        similarity_df_copy[item2_col] = similarity_df_copy[item2_col].astype(str)
        
        mask1 = similarity_df_copy[item1_col] == target_item_str
        mask2 = similarity_df_copy[item2_col] == target_item_str
        
        # Get relevant rows
        relevant_rows1 = similarity_df_copy[mask1].copy()
        relevant_rows2 = similarity_df_copy[mask2].copy()
        
        # Create consistent format - always put similar item in 'Similar_User' or 'Similar_Item' column
        if not relevant_rows1.empty:
            relevant_rows1['Similar_Item'] = relevant_rows1[item2_col]
            relevant_rows1['Similar_User'] = relevant_rows1[item2_col]
        
        if not relevant_rows2.empty:
            relevant_rows2['Similar_Item'] = relevant_rows2[item1_col]  
            relevant_rows2['Similar_User'] = relevant_rows2[item1_col]
        
        # Combine and sort by similarity score
        all_similarities = pd.concat([relevant_rows1, relevant_rows2], ignore_index=True)
        
        if all_similarities.empty:
            print(f"❌ No similarities found for '{target_item}' in the data.")
            return pd.DataFrame()
        
        # Sort by similarity score in descending order and return top N
        # Convert similarity_col to numeric, handling mixed data types
        all_similarities[similarity_col] = pd.to_numeric(all_similarities[similarity_col], errors='coerce')
        # Remove rows with NaN similarity scores  
        all_similarities = all_similarities.dropna(subset=[similarity_col])
        top_similarities = all_similarities.nlargest(top_n, similarity_col).reset_index(drop=True)
        
        return top_similarities
        
    except Exception as e:
        print(f"❌ Error in get_top_similar_items: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return pd.DataFrame()


def get_similarity_category(similarity_score):
    """
    Categorize similarity score into descriptive categories
    """
    if similarity_score >= 0.8:
        return "Very High"
    elif similarity_score >= 0.6:
        return "High" 
    elif similarity_score >= 0.4:
        return "Medium"
    elif similarity_score >= 0.2:
        return "Low"
    else:
        return "Very Low"

def get_prediction_confidence(prediction_score):
    """
    Categorize prediction score into confidence levels for reconstructed matrix
    Adjusted thresholds for 0-1 normalized prediction scores
    """
    if prediction_score >= 0.9:
        return "Excellent"
    elif prediction_score >= 0.8:
        return "High"
    elif prediction_score >= 0.6:
        return "Good"
    elif prediction_score >= 0.4:
        return "Moderate"
    elif prediction_score >= 0.2:
        return "Low"
    else:
        return "Very Low"


if __name__ == "__main__":
    main()
