from pathlib import Path
import argparse,hashlib,urllib.request

ROOT=Path(__file__).resolve().parents[1]
MODELS={
 'blaze_face_short_range.tflite':('https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite','b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f'),
 'face_landmarker.task':('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task','64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff')
}

def digest(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 parser=argparse.ArgumentParser(description='Explicitly download and verify local MediaPipe models; no photographs are read.')
 parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
 folder=ROOT/'models'
 for name,(url,expected) in MODELS.items():
  target=folder/name
  if target.exists() and digest(target)==expected:
   print(f'Verified {name}');continue
  if args.verify_only:raise SystemExit(f'Missing or invalid model: {name}')
  folder.mkdir(exist_ok=True);temporary=folder/(name+'.download')
  print(f'Downloading {name} from MediaPipe model storage')
  urllib.request.urlretrieve(url,temporary)
  if digest(temporary)!=expected:
   temporary.unlink();raise SystemExit(f'Model hash mismatch: {name}; existing file retained.')
  temporary.replace(target)
  print(f'Verified {name}')

if __name__=='__main__':main()
