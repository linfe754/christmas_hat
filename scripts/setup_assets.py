from pathlib import Path
import argparse,hashlib,json,sys,urllib.request
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]

def main():
 parser=argparse.ArgumentParser(description='Download credited noncommercial hat artwork locally. No photos are uploaded; all images remain Git-ignored.')
 parser.add_argument('--download',action='store_true',required=True,help='Fetch PNGimg artwork under the recorded CC BY-NC 4.0 terms')
 parser.parse_args()
 folder=ROOT/'assets';records=json.loads((folder/'source_manifest.json').read_text())
 for row in records:
  target=folder/row['file']
  if not target.exists():
   request=urllib.request.Request(row['download'],headers={'User-Agent':'LocalPhotoEditor/0.1'})
   with urllib.request.urlopen(request,timeout=60) as response:data=response.read()
   if hashlib.sha256(data).hexdigest()!=row['sha256']:raise SystemExit('Unexpected asset content: '+row['file'])
   target.write_bytes(data)
  elif hashlib.sha256(target.read_bytes()).hexdigest()!=row['sha256']:
   raise SystemExit('Local asset differs; refusing overwrite: '+row['file'])
 rotations=[('santa_hat_stock.png','santa_hat_fitted.png',28),('plush.png','plush_fitted.png',-17),('soft_plush.png','soft_plush_fitted.png',-22),('velvet_photo.png','velvet_photo_fitted.png',-28)]
 for source,target,angle in rotations:
  if not (folder/target).exists():
   image=Image.open(folder/source).convert('RGBA').rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)
   image.crop(image.getbbox()).save(folder/target)
 for source,target in [('plush_fitted.png','plush_right.png'),('soft_plush_fitted.png','soft_plush_right.png')]:
  if not (folder/target).exists():ImageOps.mirror(Image.open(folder/source)).save(folder/target)
 if not (folder/'christmas_hat.png').exists():
  sys.path.insert(0,str(ROOT))
  from christmas_hats.assets import make_hat
  make_hat(folder/'christmas_hat.png')
 print('Hat assets ready locally. Image files are excluded from Git.')

if __name__=='__main__':main()
