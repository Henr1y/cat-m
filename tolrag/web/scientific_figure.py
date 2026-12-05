"""Scientific plate: full signed SMS field and modeled-area distribution.

Claim: the recorded physical normal field is spatially heterogeneous; unknown
faces are distinguished from predictions. Image plate + quantitative panel.
No inferential statistics: one seeded numerical realization, not measurements.
Python rendering only; 180 x 108 mm, editable 7 pt text, PDF/SVG/600 dpi PNG.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from PIL import Image

from tolrag.skin import render_deviation_heatmap
from .jobs import atomic_json


def build_scientific_plate(folder: Path, cache: Path, summary: dict) -> None:
    destination=cache/'scientific_surface.png'
    if destination.is_file():
        return
    cache.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'sms_physical_surface.npz',allow_pickle=False) as data:
        vertices=data['vertices']; triangles=data['triangles']; values=data['vertex_deviations_mm']
        mask=np.isin(data['vertex_face_ids'],summary['modeled_face_ids'])
        bound=summary['fields']['total']['bound_um']
        raster=cache/'scientific_surface_render.png'
        render_deviation_heatmap(vertices,data['vertex_normals'],np.zeros_like(values),triangles,0,raster,
            colour_values_mm=values,signed_colours=True,full_colour_range=True,colour_map='coolwarm',
            modelled_vertex_mask=mask,include_annotations=False,show_mesh_edges=False,
            image_width=2400,image_height=1800)
        image=np.asarray(Image.open(raster).convert('RGB'))
        content=np.any(image<238,axis=2)
        y,x=np.where(content)
        if len(x):
            image=image[max(0,y.min()-20):min(len(image),y.max()+21),
                        max(0,x.min()-20):min(image.shape[1],x.max()+21)]
        areas=np.linalg.norm(np.cross(vertices[triangles[:,1]]-vertices[triangles[:,0]],
                                     vertices[triangles[:,2]]-vertices[triangles[:,0]]),axis=1)/2
        vertex_area=np.zeros(len(vertices))
        for index in range(3):
            np.add.at(vertex_area,triangles[:,index],areas/3)
        sample=values[mask]*1000
        weights=vertex_area[mask]
        bins=np.linspace(-bound,bound,51)
        counts,_=np.histogram(sample,bins=bins,weights=weights)
        area_sum=float(weights.sum())
        fractions=counts/max(area_sum,1e-12)
    with (cache/'scientific_surface_source.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['lower_um','upper_um','modeled_area_mm2','area_fraction'])
        writer.writerows(zip(bins[:-1],bins[1:],counts,fractions))
    with plt.rc_context({'font.family':'Arial','font.size':7,'axes.labelsize':7,'axes.titlesize':8,
                         'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig=plt.figure(figsize=(7.0866,4.2520),facecolor='white')  # 180 x 108 mm
        ax=fig.add_axes([.025,.24,.64,.61]);ax.imshow(image);ax.axis('off')
        ax.set_title('a  Signed physical normal deviation',loc='left',pad=8)
        hist=fig.add_axes([.72,.27,.25,.53]); centers=(bins[:-1]+bins[1:])/2
        hist.bar(centers,fractions,width=np.diff(bins),color=plt.get_cmap('coolwarm')((centers/bound+1)/2),
                 edgecolor='none',align='center')
        hist.set_xlim(-bound,bound);hist.set_xlabel('Normal deviation / µm');hist.set_ylabel('Modeled area fraction')
        hist.set_title('b  Area-weighted distribution',loc='left',pad=9)
        hist.spines[['top','right']].set_visible(False);hist.axvline(0,color='#596a7b',lw=.6,ls=':')
        cax=fig.add_axes([.10,.17,.47,.025])
        cb=fig.colorbar(ScalarMappable(norm=Normalize(-bound,bound),cmap='coolwarm'),cax=cax,orientation='horizontal')
        cb.set_label('Signed normal deviation / µm',fontsize=7)
        cb.set_ticks([-bound,0,bound]);cb.set_ticklabels([f'{-bound:.2f}','0',f'{bound:.2f}'])
        fig.suptitle('Predictive Skin Model Shape — complete carrier',x=.04,y=.98,ha='left',fontsize=10)
        fig.text(.04,.925,'Nominal geometry; raw total field; full symmetric range; no smoothing or nonlinear contrast.',fontsize=7)
        fig.text(.04,.025,f"Gray: {len(summary['unmodeled_face_ids'])} unmodeled faces. One seeded numerical realization; no physical measurements.\n"
                 f"{summary['triangle_count']:,} carrier triangles retained; {int(mask.sum()):,} modeled vertices included in panel b.",fontsize=7)
        fig.savefig(cache/'scientific_surface.pdf',facecolor='white')
        fig.savefig(cache/'scientific_surface.svg',facecolor='white')
        fig.savefig(cache/'scientific_surface.png',dpi=600,facecolor='white')
        fig.savefig(cache/'scientific_surface.tiff',dpi=600,facecolor='white',
                    pil_kwargs={'compression':'tiff_lzw'})
        plt.close(fig)
    atomic_json(cache/'scientific_figure_contract.json',{
        'schema':'CAT-M-Scientific-Surface-Plate/1.0','backend':'python','width_mm':180,'height_mm':108,
        'minimum_font_pt':7,'physical_source_sha256':summary['physical_surface_sha256'],
        'source_vertices':summary['vertex_count'],'modeled_vertices':int(mask.sum()),
        'unmodeled_vertices_excluded_from_distribution':int((~mask).sum()),
        'distribution_weight':'Lumped nominal triangle area / three per vertex, normalized over modeled area',
        'geometry_triangles_omitted':0,'scalar_smoothing':False,'color_clipping':False,
        'crop':'Whitespace-only crop of unannotated render; all visible mesh pixels retained',
        'statistical_interpretation':'Descriptive distribution of one simulated realization; no replicate inference',
        'modeled_area_mm2':area_sum})
