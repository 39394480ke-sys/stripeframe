"""Generate an original-size P3C white-frame project for a new photograph."""
import argparse
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image, ImageDraw
import trimesh

import stripe_portrait


def build(image, output, template, gamma):
    stripe_portrait.main([str(image), '--output', str(output), '--gamma', str(gamma)])
    lines = trimesh.load_mesh(output / 'lines.stl')
    # Template part 2 is centered locally, then positioned by a component transform.
    with ZipFile(template) as src:
        model = src.read('3D/3dmodel.model')
        component = ET.fromstring(model).find(".//{*}component[@objectid='2']")
        dx, dy, dz = map(float, component.get('transform').split()[-3:])
        local = lines.vertices - [32 + dx, 39.5 + dy, .64 + dz]
        vertices = ''.join('<vertex x="%.9f" y="%.9f" z="%.9f"/>' % tuple(v) for v in local)
        faces = ''.join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(f) for f in lines.faces)
        mesh = f'<mesh><vertices>{vertices}</vertices><triangles>{faces}</triangles></mesh>'.encode()
        preview = Image.open(output / 'preview.png').convert('RGB')
        cover = ImageDraw.Draw(preview)
        band = round(preview.height * 2.5 / 79)
        cover.rectangle((0, 0, preview.width, band-1), fill='white')
        cover.rectangle((0, preview.height-band, preview.width, preview.height), fill='white')
        preview.save(output / 'white_frame_preview.png')
        with ZipFile(output / 'Portrait_P3C_White_Frame.3mf', 'x', ZIP_DEFLATED) as dst:
            for name in src.namelist():
                data = src.read(name)
                if name == '3D/Objects/object_1.model':
                    data, count = re.subn(rb'(<object id="2"[^>]*>\s*)<mesh>.*?</mesh>',
                                          lambda m: m[1] + mesh, data, flags=re.S)
                    if count != 1:
                        raise ValueError('Expected a single black stripe mesh in the bundled template.')
                elif name == 'Metadata/model_settings.config':
                    root = ET.fromstring(data)
                    obj = root.find('object')
                    part = obj.find("part[@id='2']")
                    part.find('mesh_stat').set('face_count', str(len(lines.faces)))
                    base_count = int(obj.find("part[@id='1']/mesh_stat").get('face_count'))
                    obj.find('metadata[@face_count]').set('face_count', str(base_count + len(lines.faces)))
                    data = ET.tostring(root, encoding='utf-8')
                elif name in ('Metadata/plate_1.png', 'Metadata/plate_1_small.png',
                              'Metadata/top_1.png', 'Metadata/plate_no_light_1.png'):
                    size = Image.open(BytesIO(data)).size
                    thumb = preview.copy()
                    thumb.thumbnail(size, Image.Resampling.LANCZOS)
                    canvas = Image.new('RGB', size, '#555555')
                    canvas.paste(thumb, ((size[0]-thumb.width)//2, (size[1]-thumb.height)//2))
                    stream = BytesIO()
                    canvas.save(stream, format='PNG')
                    data = stream.getvalue()
                dst.writestr(name, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gamma', default=1.8, type=float)
    args = parser.parse_args()
    template = Path(__file__).parent / 'outputs/jay_white_frame/Jay_P3C_white_frame.3mf'
    build(args.image, args.output, template, args.gamma)
