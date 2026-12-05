function surfaces = parse_qif_surfaces(qifPath)
%PARSE_QIF_SURFACES Resolve QIF Face -> analytic Surface references.
arguments
    qifPath (1,1) string
end
doc = xmlread(qifPath);

surfaceTypes = ["Plane23","Cylinder23","Cone23"];
surfaceMap = containers.Map('KeyType','double','ValueType','any');
for type = surfaceTypes
    list = nodesByName(doc,type);
    for i = 1:numel(list)
        node = list{i};
        item = struct('SurfaceId',attrNum(node,'id'),'Type',type, ...
            'Origin',[NaN NaN NaN],'DirU',[NaN NaN NaN],'DirV',[NaN NaN NaN], ...
            'AxisPoint',[NaN NaN NaN],'Direction',[NaN NaN NaN], ...
            'DirBeg',[NaN NaN NaN],'DomainU',[NaN NaN],'DomainV',[NaN NaN], ...
            'DomainAngle',[NaN NaN],'Diameter',NaN,'DiameterBottom',NaN, ...
            'DiameterTop',NaN,'Length',NaN,'LoopIds',[],'LoopForms',strings(0,1), ...
            'LoopPoints',{{}});
        if type == "Plane23"
            item.Origin = childVec(node,'Origin');
            item.DirU = childVec(node,'DirU');
            item.DirV = childVec(node,'DirV');
            core=nodesByName(node,'Plane23Core');
            item.DomainU=attrVec(core{1},'domainU');
            item.DomainV=attrVec(core{1},'domainV');
        else
            item.AxisPoint = childVec(node,'AxisPoint');
            item.Direction = normalizeRow(childVec(node,'Direction'));
            item.DirBeg = normalizeRow(childVec(node,'DirBeg'));
            item.DomainAngle = childVec2(node,'DomainAngle');
            item.Length = childNum(node,'Length');
            if type == "Cylinder23"
                item.Diameter = childNum(node,'Diameter');
            else
                item.DiameterBottom = childNum(node,'DiameterBottom');
                item.DiameterTop = childNum(node,'DiameterTop');
            end
        end
        surfaceMap(item.SurfaceId) = item;
    end
end

pointMap=containers.Map('KeyType','double','ValueType','any');
points=nodesByName(doc,'Point');
for i=1:numel(points)
    xyzNode=nodesByName(points{i},'XYZ');
    if ~isempty(xyzNode) && strlength(string(points{i}.getAttribute('id')))>0
        pointMap(attrNum(points{i},'id'))=childVec(points{i},'XYZ');
    end
end
vertexMap=containers.Map('KeyType','double','ValueType','double');
vertices=nodesByName(doc,'Vertex');
for i=1:numel(vertices), vertexMap(attrNum(vertices{i},'id'))=childNum(vertices{i},'Point'); end
edgeMap=containers.Map('KeyType','double','ValueType','any');
edges=nodesByName(doc,'Edge');
for i=1:numel(edges)
    edgeMap(attrNum(edges{i},'id'))=[childNum(edges{i},'VertexBeg'),childNum(edges{i},'VertexEnd')];
end
loopMap=containers.Map('KeyType','double','ValueType','any');
loops=nodesByName(doc,'Loop');
for i=1:numel(loops)
    coedges=nodesByName(loops{i},'CoEdge'); ordered=[];
    for k=1:numel(coedges)
        oriented=nodesByName(coedges{k},'EdgeOriented'); edgeId=childNum(oriented{1},'Id');
        endpoints=edgeMap(edgeId); turned=strcmpi(char(oriented{1}.getAttribute('turned')),'true');
        if turned, endpoints=fliplr(endpoints); end
        vertexId=endpoints(1); pointId=vertexMap(vertexId); ordered(end+1,:)=pointMap(pointId); %#ok<AGROW>
    end
    loopMap(attrNum(loops{i},'id'))=struct('Form',string(loops{i}.getAttribute('form')),'Points',ordered);
end

faces = nodesByName(doc,"Face");
rows = {};
for i = 1:numel(faces)
    surfaceRefNodes = nodesByName(faces{i},"Surface");
    if isempty(surfaceRefNodes), continue; end
    surfaceId = childNum(surfaceRefNodes{1},'Id');
    if ~isKey(surfaceMap,surfaceId), continue; end
    item = surfaceMap(surfaceId);
    item.FaceId = attrNum(faces{i},'id');
    item.Label = string(faces{i}.getAttribute('label'));
    loopIdsNode=nodesByName(faces{i},'LoopIds');
    if ~isempty(loopIdsNode)
        ids=nodesByName(loopIdsNode{1},'Id'); item.LoopIds=zeros(numel(ids),1);
        item.LoopForms=strings(numel(ids),1); item.LoopPoints=cell(numel(ids),1);
        for k=1:numel(ids)
            id=str2double(string(ids{k}.getTextContent)); info=loopMap(id);
            item.LoopIds(k)=id; item.LoopForms(k)=info.Form; item.LoopPoints{k}=info.Points;
        end
    end
    rows{end+1,1} = item; %#ok<AGROW>
end
surfaces = vertcat(rows{:});
end

function nodes = nodesByName(parent,name)
allNodes = parent.getElementsByTagName('*'); nodes = {};
for k=0:allNodes.getLength-1
    node=allNodes.item(k); parts=split(string(node.getNodeName),':');
    if parts(end)==name, nodes{end+1,1}=node; end %#ok<AGROW>
end
end
function x=attrNum(node,name), x=str2double(string(node.getAttribute(char(name)))); end
function x=attrVec(node,name), x=sscanf(string(node.getAttribute(char(name))),'%f').'; end
function x=childText(node,name)
list=nodesByName(node,name); assert(~isempty(list),'Missing %s.',name);
x=strtrim(string(list{1}.getTextContent));
end
function x=childNum(node,name), x=str2double(childText(node,name)); end
function x=childVec(node,name), x=sscanf(childText(node,name),'%f').'; end
function x=childVec2(node,name)
x=sscanf(childText(node,name),'%f').'; assert(numel(x)==2,'Expected two values in %s.',name);
end
function x=normalizeRow(x), x=x/norm(x); end
