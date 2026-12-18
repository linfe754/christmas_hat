from pathlib import Path
import re,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]

def git(*args):
 return subprocess.check_output(['git','-C',str(ROOT),*args])

def main():
 paths=[p for p in git('ls-files','-z').decode().split('\0') if p]
 blocked={'raw','outputs','models','work','.venv','.uv-cache','.pytest_cache','__pycache__'}
 media={'.jpg','.jpeg','.png','.webp','.gif','.heic','.tif','.tiff','.bmp','.mp4','.wav','.mp3'}
 binaries={'.npy','.npz','.pkl','.pickle','.pt','.pth','.onnx','.safetensors','.task','.tflite','.zip'}
 secrets=[re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),re.compile(r'github_pat_[A-Za-z0-9_]{40,}')]
 problems=[]
 for name in paths:
  p=Path(name)
  if set(p.parts)&blocked and name!='raw/.gitkeep':problems.append(f'Private/local path: {name}')
  if p.suffix.lower() in binaries:problems.append(f'Local binary: {name}')
  if p.suffix.lower() in media:problems.append(f'Unapproved media: {name}')
  if p.name.startswith('.env') or p.suffix.lower() in {'.key','.pem','.pfx'}:problems.append(f'Credential filename: {name}')
  content=git('show',':'+name)
  try:
   decoded=content.decode('utf-8')
   if '\x00' in decoded or ('data:'+'image/') in decoded:problems.append(f'Binary or embedded image data: {name}')
  except UnicodeDecodeError:problems.append(f'Non-text content: {name}')
  if len(content)>10*1024*1024:problems.append(f'Unexpected large file: {name}')
  if p.suffix.lower() not in media:
   text=content.decode('utf-8',errors='replace')
   if any(pattern.search(text) for pattern in secrets):problems.append(f'Possible credential: {name}')
 if problems:
  print('\n'.join(problems));return 1
 print(f'Publication check PASS: {len(paths)} indexed files; text-only snapshot; all images, local data and credentials excluded.')
 return 0

if __name__=='__main__':sys.exit(main())
