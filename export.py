import ee
import ee.batch

# --- 1. Authenticate and Initialize ---
try:
    # Make sure 'drought-prediction-474311' is your GEE project name
    ee.Initialize(project='drought-prediction-474311') 
    print("GEE connection successful.")
except Exception as e:
    print(f"Error initializing Earth Engine: {e}")
    exit()

# ==========================================================
# == PASTE YOUR 4 NUMBERS HERE
# ==========================================================
# (These numbers come from your GEE min/max reduction script)
#
# --- THIS IS THE CRITICAL FIX ---
# Your original values were swapped. 
# NDVI_MAX (healthy vegetation) must be the positive number.
# NDVI_MIN (water/barren) must be the negative number.
#
NDVI_MIN = -0.9995809197425842 # <-- CORRECTED MIN
NDVI_MAX = 0.9995624423027039  # <-- CORRECTED MAX
# --- LST values looked correct ---
LST_MIN = -99.48898569999997
LST_MAX = 67.65219230000002
# ==========================================================

# --- 2. DEFINE YOUR AREA (Bagalkot District) ---
gaul = ee.FeatureCollection("FAO/GAUL/2015/level2")
aoi = gaul.filter(ee.Filter.And(
  ee.Filter.eq('ADM0_NAME', 'India'),
  ee.Filter.eq('ADM1_NAME', 'Karnataka'),
  ee.Filter.eq('ADM2_NAME', 'Bagalkot')
))
aoi_geom = aoi.geometry() # Get the geometry for the export

# --- 3. DEFINE DATES (22 YEARS for ~1000 images) ---
startDate = '2003-01-01'
endDate = '2024-12-31'

# --- 4. HARMONIZE ALL LANDSAT SATELLITES ---
# This section unifies Landsat 5, 7, 8, and 9
# so they all have the same band names and scales.
SENSOR_BANDS = ee.Dictionary({
  'LANDSAT_5': ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'ST_B6', 'QA_PIXEL'],
  'LANDSAT_7': ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'ST_B6', 'QA_PIXEL'],
  'LANDSAT_8': ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'ST_B10', 'QA_PIXEL'],
  'LANDSAT_9': ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'ST_B10', 'QA_PIXEL']
})
STD_NAMES = ['blue', 'green', 'red', 'nir', 'swir1', 'thermal', 'QA_PIXEL']

def harmonize(image):
  sensor = image.get('SPACECRAFT_ID')
  bands = ee.List(SENSOR_BANDS.get(sensor))
  stdNames = ee.List(STD_NAMES)
  
  # Scale optical and thermal bands
  opticalBands = bands.slice(0, 5)
  stdOpticalNames = stdNames.slice(0, 5)
  scaledOptical = image.select(opticalBands, stdOpticalNames).multiply(0.0000275).add(-0.2)
  
  thermalBand = bands.get(5)
  stdThermalName = stdNames.get(5)
  scaledThermal = image.select([thermalBand], [stdThermalName]).multiply(0.00341802).add(149.0)
  
  qaBand = bands.get(6)
  stdQaName = stdNames.get(6)
  qa = image.select([qaBand], [stdQaName])
  
  return scaledOptical.addBands(scaledThermal).addBands(qa).copyProperties(image, ['system:time_start'])

# Load and merge all collections
l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").map(harmonize)
l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").map(harmonize)
l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").map(harmonize)
l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").map(harmonize)

mergedCollection = ee.ImageCollection(l9.merge(l8).merge(l7).merge(l5))\
  .filterDate(startDate, endDate)\
  .filterBounds(aoi)

# --- 5. CLOUD MASKING & INDICES ---
def maskClouds(image):
  qa = image.select('QA_PIXEL')
  cloud = (1 << 3)
  cloudShadow = (1 << 4)
  mask = qa.bitwiseAnd(cloud).eq(0).And(qa.bitwiseAnd(cloudShadow).eq(0))
  return image.updateMask(mask)

def calculateIndices(image):
  # NDVI = (NIR - Red) / (NIR + Red)
  ndvi = image.normalizedDifference(['nir', 'red']).rename('NDVI')
  # LST = (Thermal Band) - 273.15 (to convert from Kelvin to Celsius)
  lst = image.select('thermal').subtract(273.15).rename('LST')
  return image.addBands(ndvi).addBands(lst)

# Apply all functions to the collection
finalCollection = mergedCollection.map(maskClouds).map(calculateIndices).select(['NDVI', 'LST'])

# --- 6. CALCULATE VHI (USING HARD-CODED NUMBERS) ---
# This is where the Min/Max numbers are used
def calculateVHI(image):
  # VCI = (NDVI - NDVI_min) / (NDVI_max - NDVI_min)
  vci = image.select('NDVI').subtract(NDVI_MIN).divide(NDVI_MAX - NDVI_MIN).rename('VCI')
  # TCI = (LST_max - LST) / (LST_max - LST_min)
  tci = ee.Image(LST_MAX).subtract(image.select('LST')).divide(LST_MAX - LST_MIN).rename('TCI')
  # VHI = 0.5 * VCI + 0.5 * TCI
  vhi = vci.multiply(0.5).add(tci.multiply(0.5)).rename('VHI')
  # We return all 3 bands (LST, NDVI, VHI)
  return image.select('LST', 'NDVI').addBands(vhi).toFloat()

vhiCollection = finalCollection.map(calculateVHI)

# --- 7. CREATE 5-DAY COMPOSITE ---
# This reduces the number of images by averaging all
# images found within a 5-day window.
nDays = ee.Date(endDate).difference(ee.Date(startDate), 'day')
sequence = ee.List.sequence(0, nDays, 5)
startDates = sequence.map(lambda n: ee.Date(startDate).advance(n, 'day'))

def createComposite(date):
    start = ee.Date(date)
    end = start.advance(5, 'day')
    # .mean() averages all pixels in the 5-day window
    composite = vhiCollection.filterDate(start, end).mean()\
                             .set('system:time_start', start.millis())\
                             .set('date', start.format('YYYY-MM-dd'))
    # Clip to the exact shape of the district
    return composite.clip(aoi).toFloat()

timeSeries = ee.ImageCollection.fromImages(startDates.map(createComposite))
# Filter out any 5-day windows that had no data (e.g., all clouds)
finalTimeSeries = timeSeries.filter(ee.Filter.listContains('system:band_names', 'VHI'))

# ==========================================================
# == 8. EXPORT TO GOOGLE DRIVE (Python Version)
# ==========================================================
try:
    print("Getting image list from GEE server...")
    # Get the dates of all images we are about to export
    dates = finalTimeSeries.aggregate_array('date').getInfo()
    print(f"Found {len(dates)} images to export.")
except Exception as e:
    print(f"Error getting image list: {e}")
    exit()

print(f"Submitting {len(dates)} tasks to Google Drive...")
for date in dates:
    # Find the image matching the date
    image = finalTimeSeries.filter(ee.Filter.eq('date', date)).first()
    description = 'DroughtMap_' + date.replace('-', '_')
    
    # Create an export task
    task = ee.batch.Export.image.toDrive(
      image=image, # The image to export (LST, NDVI, VHI)
      description=description,
      folder='GEE_Drought_Maps_2003_2024', # Folder in your Google Drive
      fileNamePrefix=description,
      scale=100, # 100-meter resolution
      region=aoi_geom, # Use the geometry object
      fileFormat='GeoTIFF',
      maxPixels=1e10
    )
  
    task.start() # Start the task
    print(f"Task started: {description}")

print(f"\n--- SCRIPT FINISHED ---")
print(f"All {len(dates)} export tasks have been submitted.")
print("Go to https://code.earthengine.google.com/tasks to monitor progress.")