import os
import re

def count_sloc(filepath):
    sloc = 0
    in_multiline_comment = False
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            ext = os.path.splitext(filepath)[1]
            
            if ext == '.py':
                if line.startswith('#'):
                    continue
                # For simplicity ignoring multiline docstrings logic to keep it fast, 
                # but let's exclude simple single-line ones:
                if (line.startswith('"""') and line.endswith('"""') and len(line) > 3) or \
                   (line.startswith("'''") and line.endswith("'''") and len(line) > 3):
                    continue
                sloc += 1
                
            elif ext in ['.ts', '.tsx', '.css']:
                if in_multiline_comment:
                    if '*/' in line:
                        in_multiline_comment = False
                    continue
                    
                if line.startswith('/*'):
                    if '*/' not in line:
                        in_multiline_comment = True
                    continue
                    
                if line.startswith('//'):
                    continue
                    
                sloc += 1
                
            else:
                sloc += 1
                
    return sloc

def main():
    total_sloc = 0
    backend_sloc = 0
    frontend_sloc = 0
    
    for root, _, files in os.walk('platform_core'):
        for file in files:
            if file.endswith('.py'):
                backend_sloc += count_sloc(os.path.join(root, file))
                
    for root, _, files in os.walk('frontend/src'):
        for file in files:
            if file.endswith(('.ts', '.tsx', '.css', '.html')):
                frontend_sloc += count_sloc(os.path.join(root, file))
                
    print(f"Backend SLOC: {backend_sloc}")
    print(f"Frontend SLOC: {frontend_sloc}")
    print(f"Total SLOC: {backend_sloc + frontend_sloc}")

if __name__ == '__main__':
    main()
