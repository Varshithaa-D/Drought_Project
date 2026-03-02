import ee
import ee.batch

# --- 1. Authenticate and Initialize ---
try:
    # Replace with your actual GEE project name if different
    ee.Initialize(project='drought-prediction-474311') 
    print("GEE connection successful.")
except Exception as e:
    print(f"Error initializing Earth Engine: {e}")
    exit()

# --- 2. DEFINE YOUR AREA (Bagalkot District) ---
gaul = ee.FeatureCollection("FAO/GAUL/2015/level2")
aoi = gaul.filter(ee.Filter.And(
  ee.Filter.eq('ADM0_NAME', 'India'),
  ee.Filter.eq('ADM1_NAME', 'Karnataka'),
  ee.Filter.eq('ADM2_NAME', 'Bagalkot')
))
aoi_geom = aoi.geometry()

# --- 3. DEFINE TIME PERIOD (All of 2025) ---
startDate = '2025-01-01'
endDate = '2025-12-31' 

# --- 4. LANDSAT 8/9 PROCESSING FUNCTIONS ---
def maskL8sr(image):
  # Bit 0 - Fill, Bit 1 - Dilated Cloud, Bit 2 - Cirrus
  # Bit 3 - Cloud, Bit 4 - Cloud Shadow
  cloudBitMask = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
  qa = image.select('QA_PIXEL')
  mask = qa.bitwiseAnd(cloudBitMask).eq(0)
  
  return image.updateMask(mask)\
      .select("SR_B4", "SR_B5", "ST_B10")\
      .copyProperties(image, ["system:time_start"])

# --- 5. CREATE TIME-SERIES COLLECTION (LST & NDVI) ---
l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")

mergedCollection = l9.merge(l8)\
                     .filterBounds(aoi_geom)\
                     .filterDate(startDate, endDate)\
                     .map(maskL8sr)

# --- 6. CREATE 5-DAY COMPOSITES (Smart Handling) ---
nDays = ee.Date(endDate).difference(ee.Date(startDate), 'day')
sequence = ee.List.sequence(0, nDays, 5)
startDates = sequence.map(lambda n: ee.Date(startDate).advance(n, 'day'))

def createComposite(date):
    start = ee.Date(date)
    end = start.advance(5, 'day')
    
    # Check if images exist in this 5-day window
    window_col = mergedCollection.filterDate(start, end)
    count = window_col.size()
    
    def process_images():
        composite = window_col.median()
        
        # Calculate LST (Kelvin to Celsius)
        lst = composite.select('ST_B10')\
                       .multiply(0.00341802).add(149.0).subtract(273.15)\
                       .rename('LST')
        
        # Calculate NDVI
        ndvi = composite.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
        
        # --- THE FIX IS HERE: .toFloat() ---
        # We force both bands to be Float32 so they are compatible
        return ee.Image.cat(lst, ndvi).toFloat()\
                       .set('system:time_start', start.millis())\
                       .set('date', start.format('YYYY-MM-dd'))\
                       .clip(aoi_geom)

    # If no images, return an empty image (filtered out later)
    return ee.Image(ee.Algorithms.If(count.gt(0), process_images(), ee.Image(0).set('date', 'exclude')))

timeSeries = ee.ImageCollection.fromImages(startDates.map(createComposite))

# Filter out the empty weeks
finalTimeSeries = timeSeries.filter(ee.Filter.neq('date', 'exclude'))

# --- 7. EXPORT TO GOOGLE DRIVE ---
try:
    print("Getting image list from GEE server...")
    dates = finalTimeSeries.aggregate_array('date').getInfo()
    print(f"Found {len(dates)} valid images to export for 2025.")
except Exception as e:
    print(f"Error getting image list: {e}")
    exit()

print(f"Submitting {len(dates)} tasks to Google Drive...")
for date in dates:
    # Find the composite for this date
    image = finalTimeSeries.filter(ee.Filter.eq('date', date)).first()
    description = 'InputMap_' + date.replace('-', '_')
    
    task = ee.batch.Export.image.toDrive(
      image=image,
      description=description,
      folder='GEE_2025_Inputs', 
      fileNamePrefix=description,
      dimensions='128x128', 
      region=aoi_geom,
      fileFormat='GeoTIFF',
      crs='EPSG:4326',
      maxPixels=1e10
    )
    
    task.start()
    print(f"Task started: {description}")

print(f"\n--- SCRIPT FINISHED ---")
print(f"Check your GEE Tasks tab. The error should be gone.")