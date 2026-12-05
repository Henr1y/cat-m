function results = map_nist_qif_to_ansys(qifPath, ansysDat, outputDir)
%MAP_NIST_QIF_TO_ANSYS Map the exterior Ansys mesh to QIF analytic faces.
arguments
    qifPath (1,1) string
    ansysDat (1,1) string
    outputDir (1,1) string
end
if ~isfolder(outputDir), mkdir(outputDir); end

totalTimer=tic;
parseTimer=tic;
mesh = parse_ansys_tet10(ansysDat);
surfaces = parse_qif_surfaces(qifPath);
semantic = parse_qif_semantics(qifPath);
qifAndMeshParsingSeconds=toc(parseTimer);
xyz = mesh.Nodes(:,2:4);
faces = mesh.SurfaceFaces;
centroids = (xyz(faces(:,1),:)+xyz(faces(:,2),:)+xyz(faces(:,3),:))/3;

segmentationTimer=tic;
scores = inf(size(centroids,1),numel(surfaces));
domainValid=false(size(scores));
for j=1:numel(surfaces)
    s=surfaces(j);
    if s.Type=="Plane23"
        n=cross(s.DirU,s.DirV); n=n/norm(n);
        delta=centroids-s.Origin; normalResidual=abs(delta*n.');
        u=delta*s.DirU.'; v=delta*s.DirV.';
        inRect=u>=s.DomainU(1)-1e-6 & u<=s.DomainU(2)+1e-6 & ...
            v>=s.DomainV(1)-1e-6 & v<=s.DomainV(2)+1e-6;
        inLoops=planeLoopTest(centroids,s);
        domainValid(:,j)=inRect & inLoops;
        scores(:,j)=normalResidual;
    elseif s.Type=="Cylinder23"
        d=centroids-s.AxisPoint; axial=d*s.Direction.';
        radialVector=d-axial.*s.Direction; radial=vecnorm(radialVector,2,2);
        theta=surfaceAngle(radialVector,s.Direction,s.DirBeg,s.DomainAngle);
        domainValid(:,j)=axial>=-1e-6 & axial<=s.Length+1e-6 & theta>=s.DomainAngle(1)-1e-6 & theta<=s.DomainAngle(2)+1e-6;
        scores(:,j)=abs(radial-s.Diameter/2);
    elseif s.Type=="Cone23"
        d=centroids-s.AxisPoint; axial=d*s.Direction.';
        radialVector=d-axial.*s.Direction; radial=vecnorm(radialVector,2,2);
        theta=surfaceAngle(radialVector,s.Direction,s.DirBeg,s.DomainAngle);
        radiusBottom=s.DiameterBottom/2;
        targetRadius=radiusBottom+(s.DiameterTop-s.DiameterBottom)/2.*(axial/s.Length);
        domainValid(:,j)=axial>=-1e-6 & axial<=s.Length+1e-6 & theta>=s.DomainAngle(1)-1e-6 & theta<=s.DomainAngle(2)+1e-6;
        scores(:,j)=abs(radial-targetRadius);
    end
end

rawScores=scores;
scores(~domainValid)=inf;
[residual,assignment]=min(scores,[],2);
edgeLength=median(vecnorm(xyz(faces(:,1),:)-xyz(faces(:,2),:),2,2));
accepted=residual<=max(0.25,0.35*edgeLength);
assignment(~accepted)=0;

% Boundary triangles can have vertices shared by adjacent QIF faces. Resolve
% these using mesh adjacency, but retain the analytic surface residual check.
limit=max(0.25,0.35*edgeLength);
allEdges=sort([faces(:,[1 2]);faces(:,[2 3]);faces(:,[3 1])],2);
edgeOwner=repmat((1:size(faces,1)).',3,1);
[~,~,edgeGroup]=unique(allEdges,'rows');
for pass=1:5
    unresolved=find(assignment==0); changed=0;
    for ii=1:numel(unresolved)
        t=unresolved(ii); rows=find(edgeOwner==t); neighborTriangles=[];
        for rr=rows.'
            neighborTriangles=[neighborTriangles;edgeOwner(edgeGroup==edgeGroup(rr))]; %#ok<AGROW>
        end
        neighborTriangles=unique(neighborTriangles(neighborTriangles~=t));
        candidates=unique(assignment(neighborTriangles)); candidates(candidates==0)=[];
        if isempty(candidates), continue; end
        [best,k]=min(rawScores(t,candidates));
        if best<=limit, assignment(t)=candidates(k); residual(t)=best; changed=changed+1; end
    end
    if changed==0, break; end
end
segmentationSeconds=toc(segmentationTimer);

surfaceTypes=strings(numel(surfaces),1); faceIds=zeros(numel(surfaces),1); surfaceIds=faceIds;
labels=strings(numel(surfaces),1);
for j=1:numel(surfaces)
    surfaceTypes(j)=surfaces(j).Type; faceIds(j)=surfaces(j).FaceId;
    surfaceIds(j)=surfaces(j).SurfaceId; labels(j)=surfaces(j).Label;
end

out=table((1:size(faces,1)).',mesh.SurfaceOwners,assignment,residual, ...
    'VariableNames',{'SurfaceTriangle','OwnerSolidElement','SurfaceRow','Residual'});
out.QIFFaceId=nan(height(out),1); out.QIFSurfaceId=nan(height(out),1); out.SurfaceType=strings(height(out),1);
valid=assignment>0 & isfinite(residual);
out.QIFFaceId(valid)=faceIds(assignment(valid));
out.QIFSurfaceId(valid)=surfaceIds(assignment(valid));
out.SurfaceType(valid)=surfaceTypes(assignment(valid));
writetable(out,fullfile(outputDir,'triangle_face_mapping.csv'));

counts=accumarray(assignment(valid),1,[numel(surfaces),1]);
assoc=table(faceIds,surfaceIds,labels,surfaceTypes,counts, ...
    'VariableNames',{'QIFFaceId','QIFSurfaceId','QIFFaceLabel','SurfaceType','TriangleCount'});
assoc=assoc(assoc.TriangleCount>0,:);
writetable(assoc,fullfile(outputDir,'qif_face_associations.csv'));

featureMap=outerjoin(assoc,semantic.FeatureFaces,'Keys','QIFFaceId','MergeKeys',true,'Type','left');
featureMap=outerjoin(featureMap,semantic.Characteristics,'Keys','FeatureNominalId','MergeKeys',true,'Type','left');
featureMap=outerjoin(featureMap,semantic.Datums,'Keys','FeatureNominalId','MergeKeys',true,'Type','left');
writetable(featureMap,fullfile(outputDir,'face_feature_characteristic_datum.csv'));

charTypes=semantic.Characteristics.CharacteristicType;
[charNames,~,charGroup]=unique(charTypes); charCounts=accumarray(charGroup,1);
characteristicSummary=table(charNames,charCounts,'VariableNames',{'CharacteristicType','Count'});
writetable(characteristicSummary,fullfile(outputDir,'characteristic_summary.csv'));

surfaceSummary=groupsummary(assoc,'SurfaceType','sum','TriangleCount');
writetable(surfaceSummary,fullfile(outputDir,'surface_type_summary.csv'));

allSurfaceTypes=strings(numel(surfaces),1);
for j=1:numel(surfaces), allSurfaceTypes(j)=surfaces(j).Type; end
[surfaceNames,~,surfaceGroups]=unique(allSurfaceTypes);
qifSurfaceCounts=accumarray(surfaceGroups,1);
qifSurfaceSummary=table(surfaceNames,qifSurfaceCounts,'VariableNames',{'SurfaceType','QIFFaceCount'});
writetable(qifSurfaceSummary,fullfile(outputDir,'qif_surface_count_summary.csv'));

typeCode=zeros(size(assignment)); typeCode(valid & out.SurfaceType=="Plane23")=1;
typeCode(valid & out.SurfaceType=="Cylinder23")=2;
typeCode(valid & out.SurfaceType=="Cone23")=3;
fig=figure('Visible','off','Color','w','Position',[100 100 1200 780]);
patch('Faces',faces,'Vertices',xyz,'FaceVertexCData',typeCode,'FaceColor','flat', ...
    'EdgeColor',[0.25 0.25 0.25],'LineWidth',0.12);
axis equal vis3d off; view(3); camlight headlight; lighting gouraud;
colormap([0.25 0.65 0.95; 0.95 0.55 0.2; 0.8 0.25 0.25]);
caxis([1 3]);
title('NIST CTC-01 Ansys surface mesh classified by QIF analytic surface type');
exportgraphics(fig,fullfile(outputDir,'nist_ctc_01_mapping.png'),'Resolution',180); close(fig);

% Appendix-style result: complete Face segmentation and GD&T/datum subset.
semanticFeatureIds=unique([semantic.Characteristics.FeatureNominalId;semantic.Datums.FeatureNominalId]);
semanticRows=ismember(semantic.FeatureFaces.FeatureNominalId,semanticFeatureIds);
semanticFaceIds=unique(semantic.FeatureFaces.QIFFaceId(semanticRows));
isSemanticTriangle=ismember(out.QIFFaceId,semanticFaceIds);
caseFig=figure('Visible','off','Color','w','Position',[50 50 1500 820]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
nexttile;
patch('Faces',faces,'Vertices',xyz,'FaceVertexCData',assignment,'FaceColor','flat', ...
    'EdgeColor',[0.2 0.2 0.2],'LineWidth',0.08); axis equal vis3d off; view(3);
colormap(gca,turbo(numel(surfaces))); camlight headlight; lighting gouraud;
title(sprintf('Surface mesh: split into %d QIF Faces',height(assoc)));
nexttile;
patch('Faces',faces,'Vertices',xyz,'FaceColor','none','EdgeColor',[0.72 0.72 0.72],'LineWidth',0.08); hold on;
patch('Faces',faces(isSemanticTriangle,:),'Vertices',xyz, ...
    'FaceVertexCData',assignment(isSemanticTriangle),'FaceColor','flat', ...
    'EdgeColor',[0.2 0.2 0.2],'LineWidth',0.1); axis equal vis3d off; view(3);
colormap(gca,turbo(numel(surfaces))); camlight headlight; lighting gouraud;
title(sprintf('Tolerance and datum features: %d triangles',nnz(isSemanticTriangle)));
sgtitle('NIST CTC-01 - paper-style QIF 3.0 mesh partition and association');
exportgraphics(caseFig,fullfile(outputDir,'case_study_result.png'),'Resolution',200); close(caseFig);

results=struct('NodeCount',size(mesh.Nodes,1),'SolidElementCount',size(mesh.Elements,1), ...
    'ExteriorTriangleCount',size(faces,1),'AssignedTriangleCount',nnz(valid), ...
    'UnassignedTriangleCount',nnz(~valid),'QIFAnalyticFaceCount',numel(surfaces), ...
    'MappedQIFFaceCount',height(assoc),'MedianEdgeLength',edgeLength, ...
    'MedianResidual',median(residual(valid)),'MaxAcceptedResidual',max(residual(valid)), ...
    'FeatureNominalCount',numel(unique(semantic.FeatureFaces.FeatureNominalId)), ...
    'CharacteristicCount',height(semantic.Characteristics), ...
    'DatumCount',height(semantic.Datums), ...
    'MeasurementResultCount',semantic.MeasurementResultCount, ...
    'FeatureMeasurementCount',semantic.FeatureMeasurementCount, ...
    'CharacteristicMeasurementCount',semantic.CharacteristicMeasurementCount, ...
    'MeasuredPointSetCount',semantic.MeasuredPointSetCount, ...
    'SemanticTriangleCount',nnz(isSemanticTriangle), ...
    'QIFAndMeshParsingSeconds',qifAndMeshParsingSeconds, ...
    'SegmentationSeconds',segmentationSeconds, ...
    'TotalMATLABSeconds',toc(totalTimer));
save(fullfile(outputDir,'nist_ctc_01_mapping.mat'),'results','mesh','surfaces','semantic','out','assoc','featureMap','typeCode');
fid=fopen(fullfile(outputDir,'verification.txt'),'w'); fields=fieldnames(results);
for i=1:numel(fields), fprintf(fid,'%s: %.12g\n',fields{i},results.(fields{i})); end
fclose(fid);

fid=fopen(fullfile(outputDir,'section_3_2_measurement_status.txt'),'w');
fprintf(fid,'MeasurementResults: %d\n',semantic.MeasurementResultCount);
fprintf(fid,'FeatureMeasurements: %d\n',semantic.FeatureMeasurementCount);
fprintf(fid,'CharacteristicMeasurements: %d\n',semantic.CharacteristicMeasurementCount);
fprintf(fid,'MeasuredPointSets: %d\n',semantic.MeasuredPointSetCount);
fprintf(fid,'Status: Section 3.2 mapping is not executable for this design-only QIF because it contains no Results element.\n');
fprintf(fid,'No synthetic measurement values were invented. Supply a QIF Results instance referencing this part to execute deformation mapping.\n');
fclose(fid);
end

function inside=planeLoopTest(points,s)
if isempty(s.LoopPoints), inside=true(size(points,1),1); return; end
d=points-s.Origin; qU=d*s.DirU.'; qV=d*s.DirV.';
outer=false(size(points,1),1); inner=false(size(points,1),1);
for k=1:numel(s.LoopPoints)
    poly=s.LoopPoints{k}-s.Origin; pU=poly*s.DirU.'; pV=poly*s.DirV.';
    [in,on]=inpolygon(qU,qV,pU,pV);
    if upper(s.LoopForms(k))=="OUTER", outer=outer|in|on; else, inner=inner|in|on; end
end
inside=outer & ~inner;
end

function theta=surfaceAngle(radial,direction,dirBeg,domain)
side=cross(direction,dirBeg); theta=atan2(radial*side.',radial*dirBeg.');
period=2*pi;
while any(theta<domain(1)-1e-9), mask=theta<domain(1)-1e-9; theta(mask)=theta(mask)+period; end
while any(theta>domain(2)+period+1e-9), mask=theta>domain(2)+period+1e-9; theta(mask)=theta(mask)-period; end
end
