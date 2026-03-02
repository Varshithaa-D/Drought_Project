import ee
import ee.batch

# --- 1. Authenticate and Initialize ---
try:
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

# --- 3. DEFINE TIME PERIOD (SEVERE DROUGHT YEAR 2016) ---
startDate = '2016-01-01'
endDate = '2016-12-31' 

# --- 4. LANDSAT 8 PROCESSING ---
# (Landsat 9 did not exist in 2016, so we use only Landsat 8)
def maskL8sr(image):
  cloudBitMask = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
  qa = image.select('QA_PIXEL')
  mask = qa.bitwiseAnd(cloudBitMask).eq(0)
  
  return image.updateMask(mask)\
      .select("SR_B4", "SR_B5", "ST_B10")\
      .copyProperties(image, ["system:time_start"])

l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")

mergedCollection = l8.filterBounds(aoi_geom)\
                     .filterDate(startDate, endDate)\
                     .map(maskL8sr)

# --- 5. CREATE 5-DAY COMPOSITES ---
nDays = ee.Date(endDate).difference(ee.Date(startDate), 'day')
sequence = ee.List.sequence(0, nDays, 5)
startDates = sequence.map(lambda n: ee.Date(startDate).advance(n, 'day'))

def createComposite(date):
    start = ee.Date(date)
    end = start.advance(5, 'day')
    
    window_col = mergedCollection.filterDate(start, end)
    count = window_col.size()
    
    def process_images():
        composite = window_col.median()
        
        # LST
        lst = composite.select('ST_B10')\
                       .multiply(0.00341802).add(149.0).subtract(273.15)\
                       .rename('LST')
        
        # NDVI
        ndvi = composite.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
        
        # Combine and force to Float (Fixes the export error)
        return ee.Image.cat(lst, ndvi).toFloat()\
                       .set('system:time_start', start.millis())\
                       .set('date', start.format('YYYY-MM-dd'))\
                       .clip(aoi_geom)

    return ee.Image(ee.Algorithms.If(count.gt(0), process_images(), ee.Image(0).set('date', 'exclude')))

timeSeries = ee.ImageCollection.fromImages(startDates.map(createComposite))
finalTimeSeries = timeSeries.filter(ee.Filter.neq('date', 'exclude'))

# --- 6. EXPORT TO GOOGLE DRIVE ---
try:
    print("Getting 2016 image list...")
    dates = finalTimeSeries.aggregate_array('date').getInfo()
    print(f"Found {len(dates)} images for 2016.")
except Exception as e:
    print(f"Error: {e}")
    exit()

print(f"Submitting {len(dates)} tasks...")
for date in dates:
    image = finalTimeSeries.filter(ee.Filter.eq('date', date)).first()
    description = 'InputMap_' + date.replace('-', '_')
    
    task = ee.batch.Export.image.toDrive(
      image=image,
      description=description,
      folder='GEE_2016_Validation', # New folder for 2016 data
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
print("Go to Google Drive -> 'GEE_2016_Validation' folder.")