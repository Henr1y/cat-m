function semantic = parse_qif_semantics(qifPath)
%PARSE_QIF_SEMANTICS Extract Face-Feature-Characteristic-Datum ID chains.
doc=xmlread(qifPath);

containerNodes=nodesByName(doc,'FeatureNominals');
featureNodes=childrenOf(containerNodes{1});
featureRows={};
for i=1:numel(featureNodes)
    node=featureNodes{i}; type=localName(node);
    if ~endsWith(type,'FeatureNominal'), continue; end
    nominalId=attrNum(node,'id'); name=optionalText(node,'Name',"Nominal "+nominalId);
    idsContainer=nodesByName(node,'EntityInternalIds'); faceIds=[];
    if ~isempty(idsContainer), faceIds=directIdValues(idsContainer{1}); end
    for faceId=faceIds(:).'
        featureRows(end+1,:)={nominalId,type,name,faceId}; %#ok<AGROW>
    end
end
if isempty(featureRows)
    featureFaces=table([],strings(0,1),strings(0,1),[], 'VariableNames',{'FeatureNominalId','FeatureType','FeatureName','QIFFaceId'});
else
    featureFaces=cell2table(featureRows,'VariableNames',{'FeatureNominalId','FeatureType','FeatureName','QIFFaceId'});
end

containerNodes=nodesByName(doc,'CharacteristicDefinitions');
definitionNodes=childrenOf(containerNodes{1});
definitionMap=containers.Map('KeyType','double','ValueType','char');
for i=1:numel(definitionNodes)
    if ~endsWith(localName(definitionNodes{i}),'CharacteristicDefinition'), continue; end
    definitionMap(attrNum(definitionNodes{i},'id'))=char(localName(definitionNodes{i}));
end
containerNodes=nodesByName(doc,'CharacteristicNominals');
characteristicNodes=childrenOf(containerNodes{1}); charRows={};
for i=1:numel(characteristicNodes)
    node=characteristicNodes{i}; type=localName(node);
    if ~endsWith(type,'CharacteristicNominal'), continue; end
    nominalId=attrNum(node,'id'); defId=childNum(node,'CharacteristicDefinitionId');
    name=optionalText(node,'Name',type); featureIdsContainer=nodesByName(node,'FeatureNominalIds');
    if isempty(featureIdsContainer), continue; end
    featureIds=directIdValues(featureIdsContainer{1});
    for featureId=featureIds(:).'
        charRows(end+1,:)={nominalId,defId,string(definitionMap(defId)),type,name,featureId}; %#ok<AGROW>
    end
end
characteristics=cell2table(charRows,'VariableNames',{'CharacteristicNominalId','CharacteristicDefinitionId','CharacteristicType','CharacteristicNominalType','CharacteristicName','FeatureNominalId'});

datumNodes=nodesByName(doc,'DatumDefinition'); datumRows={};
for i=1:numel(datumNodes)
    node=datumNodes{i}; datumId=attrNum(node,'id');
    label=optionalText(node,'DatumLabel',optionalText(node,'Name',"Datum "+datumId));
    fcont=nodesByName(node,'FeatureNominalIds'); if isempty(fcont), continue; end
    featureIds=directIdValues(fcont{1});
    for featureId=featureIds(:).'
        datumRows(end+1,:)={datumId,label,featureId}; %#ok<AGROW>
    end
end
datums=cell2table(datumRows,'VariableNames',{'DatumDefinitionId','DatumLabel','FeatureNominalId'});

semantic.FeatureFaces=featureFaces;
semantic.Characteristics=characteristics;
semantic.Datums=datums;
semantic.MeasurementResultCount=numel(nodesByName(doc,'MeasurementResults'));
semantic.FeatureMeasurementCount=countSuffix(doc,'FeatureMeasurement');
semantic.CharacteristicMeasurementCount=countSuffix(doc,'CharacteristicMeasurement');
semantic.MeasuredPointSetCount=numel(nodesByName(doc,'MeasuredPointSet'));
end

function n=countSuffix(doc,suffix)
all=doc.getElementsByTagName('*'); n=0;
for i=0:all.getLength-1, if endsWith(localName(all.item(i)),suffix), n=n+1; end, end
end
function children=childrenOf(node)
list=node.getChildNodes; children={};
for i=0:list.getLength-1
    x=list.item(i); if x.getNodeType==x.ELEMENT_NODE, children{end+1,1}=x; end %#ok<AGROW>
end
end
function name=localName(node), p=split(string(node.getNodeName),':'); name=p(end); end
function nodes=nodesByName(parent,name)
all=parent.getElementsByTagName('*'); nodes={};
for i=0:all.getLength-1, x=all.item(i); if localName(x)==name, nodes{end+1,1}=x; end, end %#ok<AGROW>
end
function x=attrNum(node,name), x=str2double(string(node.getAttribute(char(name)))); end
function x=childNum(node,name), list=nodesByName(node,name); x=str2double(string(list{1}.getTextContent)); end
function x=optionalText(node,name,fallback)
list=nodesByName(node,name); if isempty(list), x=string(fallback); else, x=strtrim(string(list{1}.getTextContent)); end
end
function ids=directIdValues(node)
children=childrenOf(node); ids=[];
for i=1:numel(children), if localName(children{i})=="Id", ids(end+1,1)=str2double(string(children{i}.getTextContent)); end, end %#ok<AGROW>
end
