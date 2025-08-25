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
            # Read Excel file with appropriate engine
            try:
                if file_extension == '.xlsx':
                    # Use openpyxl for .xlsx files
                    data = pd.read_excel(file_path, engine='openpyxl')
                else:
                    # Use xlrd for .xls files
                    data = pd.read_excel(file_path, engine='xlrd')
                print(f"✅ Excel file loaded successfully! ({len(data)} rows, {len(data.columns)} columns)")
            except Exception as e:
                print(f"❌ Error loading Excel file: {e}")
                print(f"   File: {file_path}")
                print(f"   Extension: {file_extension}")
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
    if matrix.values.std() == 0:
        print("Warning: All values in the matrix are the same. Normalization may not be meaningful.")
        print("Proceeding with original matrix...")
        return matrix
    
    try:
        normalized_matrix = matrix.sub(matrix.mean(axis=1), axis=0)
        print("Data normalized (mean-centered).")
        return normalized_matrix
    except Exception as e:
        print(f"Error normalizing matrix: {e}")
        print("Using original matrix without normalization...")
        return matrix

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

def matrix_factorization_als(matrix, factors=10, iterations=20, regularization=0.1):
    """Matrix factorization using Alternating Least Squares (ALS)"""
    try:
        print(f"🔄 Starting ALS matrix factorization...")
        print(f"   Factors: {factors}, Iterations: {iterations}, Regularization: {regularization}")
        
        # Convert to sparse matrix for ALS (ALS works better with sparse data)
        sparse_matrix = sparse.csr_matrix(matrix)
        
        # Dump sparse matrix information
        dump_sparse_matrix_info(sparse_matrix, "User-Item Interaction Matrix")
        
        # Export sparse matrix to CSV for detailed inspection
        print(f"\n💾 Exporting sparse matrix for inspection...")
        matrix_file, summary_file = export_sparse_matrix_to_csv(
            sparse_matrix, 
            "user_item_sparse_matrix.csv",
            user_labels=None,  # Will auto-generate user_00001, user_00002, etc.
            item_labels=None   # Will auto-generate item_00001, item_00002, etc.
        )
        
        # Initialize ALS model
        model = AlternatingLeastSquares(
            factors=factors,
            iterations=iterations,
            regularization=regularization,
            random_state=42,
            use_native=True,
            use_cg=True
        )
        
        # Fit the model
        model.fit(sparse_matrix.T)  # ALS expects item-user matrix
        
        # Extract factor matrices
        user_factors = model.user_factors
        item_factors = model.item_factors
        
        print(f"✅ ALS matrix factorization completed successfully!")
        print(f"   User factors shape: {user_factors.shape}")
        print(f"   Item factors shape: {item_factors.shape}")
        
        # Calculate similarities from the factorized matrices
        user_similarity = cosine_similarity(user_factors)
        item_similarity = cosine_similarity(item_factors)
        
        return user_similarity, item_similarity, user_factors, item_factors
        
    except Exception as e:
        print(f"❌ ALS factorization error: {e}")
        return None, None, None, None

def select_collaborative_filtering_methods():
    """Allow user to select which collaborative filtering methods to use"""
    print("\n" + "="*60)
    print("🎯 SELECT COLLABORATIVE FILTERING METHODS")
    print("="*60)
    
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
                'Has_Item_Similarity': 'Yes' if result['item_pairs_df'] is not None else 'No'
            })
        
        overview_df = pd.DataFrame(method_overview)
        overview_filename = os.path.join(output_path, f"{base_name}_Method_Overview.csv")
        overview_df.to_csv(overview_filename, index=False)
        created_files.append(overview_filename)
        
        # Files 2+: Individual method results (top 100 only to save space)
        for method_key, result in all_method_results.items():
            method_name_clean = method_key.replace('_', ' ').title().replace(' ', '_')
            
            # User similarities for this method (top 100 only)
            if result['user_pairs_df'] is not None:
                user_pairs_data = result['user_pairs_df']
                if isinstance(user_pairs_data, dict) and 'top_100' in user_pairs_data:
                    # Handle dictionary format with top_100 key
                    user_data = user_pairs_data['top_100']
                else:
                    # Handle direct DataFrame format
                    user_data = user_pairs_data
                
                if not user_data.empty:
                    filename = os.path.join(output_path, f"{base_name}_{method_name_clean}_Users_Top100.csv")
                    user_data.head(100).to_csv(filename, index=False)
                    created_files.append(filename)
            
            # Item similarities for this method (top 100 only)
            if result['item_pairs_df'] is not None:
                item_pairs_data = result['item_pairs_df']
                if isinstance(item_pairs_data, dict) and 'top_100' in item_pairs_data:
                    # Handle dictionary format with top_100 key
                    item_data = item_pairs_data['top_100']
                else:
                    # Handle direct DataFrame format
                    item_data = item_pairs_data
                
                if not item_data.empty:
                    filename = os.path.join(output_path, f"{base_name}_{method_name_clean}_Items_Top100.csv")
                    item_data.head(100).to_csv(filename, index=False)
                    created_files.append(filename)
        
        # Summary comparison file
        comparison_data = []
        for method_key, result in all_method_results.items():
            if result['user_pairs_df'] is not None:
                user_pairs_data = result['user_pairs_df']
                if isinstance(user_pairs_data, dict) and 'all_pairs' in user_pairs_data:
                    user_data = user_pairs_data['all_pairs']
                else:
                    user_data = user_pairs_data
                
                if not user_data.empty:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'User Similarity',
                        'Total_Pairs': len(user_data),
                        'Average_Similarity': user_data['Similarity_Score'].mean(),
                        'Max_Similarity': user_data['Similarity_Score'].max(),
                        'Min_Similarity': user_data['Similarity_Score'].min(),
                        'Std_Similarity': user_data['Similarity_Score'].std(),
                        'High_Similarity_Count': len(user_data[user_data['Similarity_Score'] >= 0.7])
                    })
            
            if result['item_pairs_df'] is not None:
                item_pairs_data = result['item_pairs_df']
                if isinstance(item_pairs_data, dict) and 'all_pairs' in item_pairs_data:
                    item_data = item_pairs_data['all_pairs']
                else:
                    item_data = item_pairs_data
                
                if not item_data.empty:
                    comparison_data.append({
                        'Method': result['method_name'],
                        'Type': 'Item Similarity', 
                        'Total_Pairs': len(item_data),
                        'Average_Similarity': item_data['Similarity_Score'].mean(),
                        'Max_Similarity': item_data['Similarity_Score'].max(),
                        'Min_Similarity': item_data['Similarity_Score'].min(),
                        'Std_Similarity': item_data['Similarity_Score'].std(),
                        'High_Similarity_Count': len(item_data[item_data['Similarity_Score'] >= 0.7])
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

# Main function
def main():
    # Prompt user for the data file path (Excel or CSV)
    print("🔄 COLLABORATIVE FILTERING DATA LOADER")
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
        
        # Step 4: Normalize the data for this method
        method_normalized_matrix = normalize_matrix(method_interaction_matrix)
        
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
            # Use configured ALS parameters or defaults
            if als_config:
                als_result = matrix_factorization_als(
                    method_normalized_matrix, 
                    factors=als_config['factors'],
                    iterations=als_config['iterations'],
                    regularization=als_config['regularization']
                )
            else:
                # Fallback to defaults if no config provided
                als_result = matrix_factorization_als(method_normalized_matrix)
                
            if als_result[0] is not None:  # Check if ALS succeeded
                method_user_similarity, method_item_similarity, method_user_factors, method_item_factors = als_result
                print(f"   ✅ ALS factorization similarities computed")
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
            
            method_user_pairs_df = None
            method_item_pairs_df = None
            
            # Generate similarity tables based on what's available for this method
            if result['user_similarity'] is not None:
                print(f"   📊 Generating user similarity table for {method_name}...")
                method_user_pairs_df = generate_similarity_table(
                    result['user_similarity'], result['actual_users'], 
                    title=f"USER SIMILARITY - {method_name.upper()}", top_n=25
                )
            
            if result['item_similarity'] is not None:
                print(f"   📊 Generating item similarity table for {method_name}...")
                method_item_pairs_df = generate_similarity_table(
                    result['item_similarity'], result['actual_items'], 
                    title=f"ITEM SIMILARITY - {method_name.upper()}", top_n=25
                )
            
            all_method_results[method_key] = {
                'method_name': method_name,
                'user_pairs_df': method_user_pairs_df,
                'item_pairs_df': method_item_pairs_df,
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
                    csv_files = create_comprehensive_csv_report(
                        method_result['user_pairs_df'], method_result['item_pairs_df'], 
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
    
    # Interactive Recommendation System
    try:
        interactive_recommendations(all_method_results, data, columns_config)
    except Exception as e:
        print(f"Interactive recommendations error: {e}")


def interactive_recommendations(method_results, data, columns_config):
    """
    Interactive system to get top 50 similar users or items based on user input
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
            # User recommendations
            if method_data['user_pairs_df'] is None:
                print("❌ No user similarity data available for this method.")
                continue
            
            # Handle if user_pairs_df is a dictionary or direct DataFrame
            user_pairs_data = method_data['user_pairs_df']
            if isinstance(user_pairs_data, dict):
                user_pairs_df = user_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                user_pairs_df = user_pairs_data
            
            if user_pairs_df.empty:
                print("❌ No user similarity data available.")
                continue
                
            user_column = config.get('user', 'User')
            unique_users = sorted(data[user_column].unique())
            
            print(f"\n👥 FIND SIMILAR USERS")
            print(f"Available Users (total: {len(unique_users)}):")
            print("� Enter the exact USER ID you want to find similar users for...")
            print(f"💡 Examples: {', '.join(unique_users[:5])}")
            
            target_user = input(f"\n🎯 Enter USER ID: ").strip()
            
            if target_user not in unique_users:
                print(f"❌ User '{target_user}' not found. Available users: {len(unique_users)}")
                show_more = input("Would you like to see more user examples? (y/n): ").strip().lower()
                if show_more == 'y':
                    print("\n� More user examples:")
                    for i in range(0, min(50, len(unique_users)), 10):
                        batch = unique_users[i:i+10]
                        print(f"   {', '.join(batch)}")
                continue
            
            # Get top 50 similar users
            print(f"\n🔍 Finding recommendations for user '{target_user}'...")
            user_similarities = get_top_similar_items(
                user_pairs_df, target_user, top_n=50, 
                item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'
            )
            
            # Get top 50 items for this user (if item similarity data exists)
            item_recommendations = pd.DataFrame()
            if method_data['item_pairs_df'] is not None:
                # Handle if item_pairs_df is a dictionary or direct DataFrame
                item_pairs_data = method_data['item_pairs_df']
                if isinstance(item_pairs_data, dict):
                    item_pairs_df = item_pairs_data.get('all_pairs', pd.DataFrame())
                else:
                    item_pairs_df = item_pairs_data
                
                if not item_pairs_df.empty:
                    # Get items this user has interacted with
                    item_column = config.get('item', 'Item')
                    user_items = data[data[user_column] == target_user][item_column].unique()
                    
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
            
            # Display Results
            print(f"\n🎯 COMPREHENSIVE RECOMMENDATIONS FOR USER '{target_user}'")
            print(f"Method: {method_name}")
            print("=" * 100)
            
            # 1. Similar Users
            if not user_similarities.empty:
                print(f"\n👥 TOP 50 SIMILAR USERS")
                print("-" * 80)
                print(f"{'Rank':<5} {'Similar User':<40} {'Similarity':<12} {'Category':<15}")
                print("-" * 80)
                
                for idx, row in user_similarities.head(50).iterrows():
                    similarity = row['Similarity_Score']
                    similar_user = row['Similar_User']
                    category = get_similarity_category(similarity)
                    print(f"{idx+1:<5} {similar_user[:39]:<40} {similarity:>8.3f} {'':>4} {category:<15}")
            else:
                print(f"\n❌ No similar users found for '{target_user}'.")
            
            # 2. Recommended Items
            if not item_recommendations.empty:
                print(f"\n🛍️ TOP 50 RECOMMENDED ITEMS FOR THIS USER")
                print("-" * 90)
                print(f"{'Rank':<5} {'Recommended Item':<50} {'Similarity':<12} {'Category':<15}")
                print("-" * 90)
                
                for idx, row in item_recommendations.head(50).iterrows():
                    similarity = row['Similarity_Score']
                    recommended_item = row['Similar_Item']
                    category = get_similarity_category(similarity)
                    print(f"{idx+1:<5} {recommended_item[:49]:<50} {similarity:>8.3f} {'':>4} {category:<15}")
            else:
                print(f"\n❌ No item recommendations available for '{target_user}'.")
            
            # Save to CSV
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
            downloads_path.mkdir(parents=True, exist_ok=True)
            
            # Save similar users
            if not user_similarities.empty:
                user_csv_path = downloads_path / f"User_{target_user}_SimilarUsers_{timestamp}.csv"
                user_similarities.head(50).to_csv(user_csv_path, index=False)
                print(f"\n💾 Similar users saved: {user_csv_path}")
            
            # Save recommended items
            if not item_recommendations.empty:
                item_csv_path = downloads_path / f"User_{target_user}_RecommendedItems_{timestamp}.csv"
                item_recommendations.head(50).to_csv(item_csv_path, index=False)
                print(f"💾 Recommended items saved: {item_csv_path}")
            
            print(f"\n✅ Comprehensive recommendations for user '{target_user}' completed!")
            
        elif choice == '2':
            # Item recommendations  
            if method_data['item_pairs_df'] is None:
                print("❌ No item similarity data available for this method.")
                continue
            
            # Handle if item_pairs_df is a dictionary or direct DataFrame
            item_pairs_data = method_data['item_pairs_df']
            if isinstance(item_pairs_data, dict):
                item_pairs_df = item_pairs_data.get('all_pairs', pd.DataFrame())
            else:
                item_pairs_df = item_pairs_data
            
            if item_pairs_df.empty:
                print("❌ No item similarity data available.")
                continue
                
            item_column = config.get('item', 'Item')
            unique_items = sorted(data[item_column].unique())
            
            print(f"\n🛍️ FIND COMPREHENSIVE ITEM RECOMMENDATIONS")
            print(f"Available Items (total: {len(unique_items)}):")
            print("📝 Enter the exact ITEM ID you want to analyze...")
            print(f"💡 Examples: {', '.join(unique_items[:3])}")
            
            target_item = input(f"\n🎯 Enter ITEM ID: ").strip()
            
            if target_item not in unique_items:
                print(f"❌ Item '{target_item}' not found. Available items: {len(unique_items)}")
                show_more = input("Would you like to see more item examples? (y/n): ").strip().lower()
                if show_more == 'y':
                    print("\n📋 More item examples:")
                    for i in range(0, min(50, len(unique_items)), 5):
                        batch = unique_items[i:i+5]
                        print(f"   {', '.join(batch)}")
                continue
            
            # Get top 50 similar items
            print(f"\n🔍 Finding comprehensive recommendations for item '{target_item}'...")
            item_similarities = get_top_similar_items(
                item_pairs_df, target_item, top_n=50,
                item1_col='Item_1', item2_col='Item_2', similarity_col='Similarity_Score'
            )
            
            # Get top 50 users who might like this item (if user similarity data exists)
            user_recommendations = pd.DataFrame()
            if method_data['user_pairs_df'] is not None:
                # Handle if user_pairs_df is a dictionary or direct DataFrame
                user_pairs_data = method_data['user_pairs_df']
                if isinstance(user_pairs_data, dict):
                    user_pairs_df = user_pairs_data.get('all_pairs', pd.DataFrame())
                else:
                    user_pairs_df = user_pairs_data
                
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
            
            # Display Results
            print(f"\n🎯 COMPREHENSIVE RECOMMENDATIONS FOR ITEM '{target_item}'")
            print(f"Method: {method_name}")
            print("=" * 100)
            
            # 1. Similar Items
            if not item_similarities.empty:
                print(f"\n🛍️ TOP 50 SIMILAR ITEMS")
                print("-" * 90)
                print(f"{'Rank':<5} {'Similar Item':<50} {'Similarity':<12} {'Category':<15}")
                print("-" * 90)
                
                for idx, row in item_similarities.head(50).iterrows():
                    similarity = row['Similarity_Score']
                    similar_item = row['Similar_Item']
                    category = get_similarity_category(similarity)
                    print(f"{idx+1:<5} {similar_item[:49]:<50} {similarity:>8.3f} {'':>4} {category:<15}")
            else:
                print(f"\n❌ No similar items found for '{target_item}'.")
            
            # 2. Recommended Users (who might like this item)
            if not user_recommendations.empty:
                print(f"\n👥 TOP 50 USERS WHO MIGHT LIKE THIS ITEM")
                print("-" * 80)
                print(f"{'Rank':<5} {'Potential User':<40} {'Similarity':<12} {'Category':<15}")
                print("-" * 80)
                
                for idx, row in user_recommendations.head(50).iterrows():
                    similarity = row['Similarity_Score']
                    recommended_user = row['Similar_User']
                    category = get_similarity_category(similarity)
                    print(f"{idx+1:<5} {recommended_user[:39]:<40} {similarity:>8.3f} {'':>4} {category:<15}")
            else:
                print(f"\n❌ No user recommendations available for '{target_item}'.")
            
            # Save to CSV
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            downloads_path = Path("C:/Users/pramadasan/Downloads/CollaborativeFilter/Reports")
            downloads_path.mkdir(parents=True, exist_ok=True)
            
            # Save similar items
            if not item_similarities.empty:
                item_csv_path = downloads_path / f"Item_{target_item}_SimilarItems_{timestamp}.csv"
                item_similarities.head(50).to_csv(item_csv_path, index=False)
                print(f"\n💾 Similar items saved: {item_csv_path}")
            
            # Save recommended users
            if not user_recommendations.empty:
                user_csv_path = downloads_path / f"Item_{target_item}_PotentialUsers_{timestamp}.csv"
                user_recommendations.head(50).to_csv(user_csv_path, index=False)
                print(f"💾 Potential users saved: {user_csv_path}")
            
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
        mask1 = similarity_df[item1_col] == target_item
        mask2 = similarity_df[item2_col] == target_item
        
        # Get relevant rows
        relevant_rows1 = similarity_df[mask1].copy()
        relevant_rows2 = similarity_df[mask2].copy()
        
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


if __name__ == "__main__":
    main()
