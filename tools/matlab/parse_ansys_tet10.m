function mesh = parse_ansys_tet10(datPath)
%PARSE_ANSYS_TET10 Read NBLOCK and compact SOLID187 EBLOCK from Mechanical.
arguments
    datPath (1,1) string
end

lines = readlines(datPath);
nStart = find(startsWith(lower(strtrim(lines)), "nblock,"), 1);
assert(~isempty(nStart), 'NBLOCK was not found.');
nEndRel = find(strtrim(lines(nStart+2:end)) == "-1", 1);
nEnd = nStart + 1 + nEndRel;
nodeLines = lines(nStart+2:nEnd-1);
nodes = zeros(numel(nodeLines),4);
for i = 1:numel(nodeLines)
    values = sscanf(nodeLines(i), '%f').';
    nodes(i,:) = values(1:4);
end

eStart = find(startsWith(lower(strtrim(lines)), "eblock,11,compact"), 1);
assert(~isempty(eStart), 'Compact EBLOCK was not found.');
eEndRel = find(strtrim(lines(eStart+2:end)) == "-1", 1);
eEnd = eStart + 1 + eEndRel;
elementLines = lines(eStart+2:eEnd-1);
elements = zeros(numel(elementLines),11);
for i = 1:numel(elementLines)
    values = sscanf(elementLines(i), '%f').';
    elements(i,:) = values(1:11);
end

% SOLID187 ordering: element id followed by 10 node ids; the first four are corners.
cornerIds = elements(:,2:5);
[found, corners] = ismember(cornerIds, nodes(:,1));
assert(all(found,'all'), 'Some SOLID187 corner nodes were not found in NBLOCK.');

allFaces = [corners(:,[1 2 3]); corners(:,[1 4 2]); ...
            corners(:,[2 4 3]); corners(:,[3 4 1])];
allFaceOwners = repelem(elements(:,1),4,1);
faceKey = sort(allFaces,2);
[~,~,group] = unique(faceKey,'rows');
counts = accumarray(group,1);
exterior = counts(group) == 1;

mesh.Nodes = nodes;
mesh.Elements = elements;
mesh.SurfaceFaces = allFaces(exterior,:);
mesh.SurfaceOwners = allFaceOwners(exterior);
end
