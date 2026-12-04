unit userscript;

// FO4GrassLODGen resource-copy helper - session protocol 2.
//
// xEdit is started ONCE per build. This script then serves every copy job the
// Python generator sends and only returns (so that -autoexit can close xEdit)
// when a job contains QUIT=1 or no job arrives for IdleLimitMs.
//
// The xEdit boundary is unchanged and deliberately tiny: resolve the winning
// version of each exact Data-relative resource and copy it to a staging tree.
// Python owns all parsing and dependency discovery.
//
// Files, all inside the Edit Scripts folder:
//   FO4GrassLOD_Copy.session.txt            TOKEN=<id> and OUT=<staging root>
//   FO4GrassLOD_Copy.<id>.job.<n>.txt       RESOURCE=<path> lines, optional QUIT=1
//   FO4GrassLOD_Copy.<id>.result.<n>.txt    COPIED=/MISSING= lines, END=<n> last
//
// A job may also contain LOADORDER=1 (grass cache generation).
// The result then lists DATAPATH=<Data folder> and one PLUGIN=<file name> line per
// loaded module, in load order. Python reads the plugins itself.
// (0.2.9.42) It also lists CONTAINER=<archive or folder> lines: xEdit's resource
// containers (ResourceContainerList), in the order xEdit asks them; the last one
// that has a file is the one ResourceCopy copies it from.
//
// Jobs are numbered 1, 2, 3, ... Python creates each job file with an atomic
// rename, so a job that exists is always complete. A result is complete only
// when its last line is END=<n>.

const
  PollMs = 20;
  IdleLimitMs = 180000;

var
  BasePath, OutRoot: string;

function SessionValue(sl: TStringList; key: string): string;
var
  i: Integer;
  line, prefix: string;
begin
  Result := '';
  prefix := key + '=';
  for i := 0 to Pred(sl.Count) do begin
    line := Trim(sl[i]);
    if Pos(prefix, line) = 1 then begin
      Result := Copy(line, Length(prefix) + 1, Length(line));
      Exit;
    end;
  end;
end;

function LoadLines(sl: TStringList; fileToLoad: string): Boolean;
var
  attempt: Integer;
begin
  // A virus scanner can hold a freshly renamed file open for a moment.
  Result := False;
  attempt := 0;
  while (not Result) and (attempt < 100) do begin
    try
      sl.LoadFromFile(fileToLoad);
      Result := True;
    except
      Sleep(PollMs);
    end;
    attempt := attempt + 1;
  end;
end;

// Serves job <seq>. Returns True when that job asked the session to end.
function ServeJob(seq: Integer): Boolean;
var
  job, res, containers: TStringList;
  i, k, copied, missing, listed: Integer;
  line, resName: string;
begin
  Result := False;
  copied := 0;
  missing := 0;
  listed := 0;
  job := TStringList.Create;
  res := TStringList.Create;
  try
    if not LoadLines(job, BasePath + 'job.' + IntToStr(seq) + '.txt') then begin
      AddMessage('FO4GrassLOD: cannot read job ' + IntToStr(seq) + '; ending session');
      Result := True;
      Exit;
    end;

    for i := 0 to Pred(job.Count) do begin
      line := Trim(job[i]);
      if line = 'QUIT=1' then
        Result := True;
      if Pos('RESOURCE=', line) <> 1 then Continue;
      resName := Copy(line, 10, Length(line));
      if ResourceExists(resName) then begin
        try
          ResourceCopy('', resName, OutRoot);
          res.Add('COPIED=' + resName);
          copied := copied + 1;
        except
          res.Add('MISSING=' + resName);
          missing := missing + 1;
        end;
      end else begin
        res.Add('MISSING=' + resName);
        missing := missing + 1;
      end;
    end;

    for i := 0 to Pred(job.Count) do begin
      if Trim(job[i]) <> 'LOADORDER=1' then Continue;
      res.Add('DATAPATH=' + DataPath);
      for k := 0 to Pred(FileCount) do
        res.Add('PLUGIN=' + GetFileName(FileByIndex(k)));
      listed := FileCount;
      containers := TStringList.Create;
      try
        try
          ResourceContainerList(containers);
          for k := 0 to Pred(containers.Count) do
            res.Add('CONTAINER=' + containers[k]);
        except
          // (no container list: Python leaves the meshes to xEdit's copy)
          AddMessage('FO4GrassLOD: no resource container list');
        end;
      finally
        containers.Free;
      end;
      Break;
    end;

    res.Add('END=' + IntToStr(seq));
    res.SaveToFile(BasePath + 'result.' + IntToStr(seq) + '.txt');
    AddMessage('FO4GrassLOD: job ' + IntToStr(seq) + ': ' + IntToStr(copied)
      + ' copied, ' + IntToStr(missing) + ' missing, ' + IntToStr(listed) + ' modules listed');
  finally
    job.Free;
    res.Free;
  end;
end;

function Initialize: Integer;
var
  session: TStringList;
  sessionPath, token: string;
  seq, idle: Integer;
  done: Boolean;
begin
  Result := 0;
  BasePath := ScriptsPath;
  if (Length(BasePath) > 0) and (BasePath[Length(BasePath)] <> '\') then
    BasePath := BasePath + '\';
  sessionPath := BasePath + 'FO4GrassLOD_Copy.session.txt';
  if not FileExists(sessionPath) then begin
    AddMessage('FO4GrassLOD: missing session file ' + sessionPath);
    Result := 1;
    Exit;
  end;

  token := '';
  OutRoot := '';
  session := TStringList.Create;
  try
    session.LoadFromFile(sessionPath);
    token := SessionValue(session, 'TOKEN');
    OutRoot := SessionValue(session, 'OUT');
  finally
    session.Free;
  end;
  if token = '' then begin
    AddMessage('FO4GrassLOD: session has no TOKEN=');
    Result := 1;
    Exit;
  end;
  if OutRoot = '' then begin
    AddMessage('FO4GrassLOD: session has no OUT=');
    Result := 1;
    Exit;
  end;
  BasePath := BasePath + 'FO4GrassLOD_Copy.' + token + '.';

  seq := 1;
  done := False;
  while not done do begin
    idle := 0;
    while not FileExists(BasePath + 'job.' + IntToStr(seq) + '.txt') do begin
      if idle >= IdleLimitMs then begin
        AddMessage('FO4GrassLOD: no job ' + IntToStr(seq) + ' arrived; ending session');
        Result := 1;
        Exit;
      end;
      Sleep(PollMs);
      idle := idle + PollMs;
    end;
    done := ServeJob(seq);
    seq := seq + 1;
  end;
  AddMessage('FO4GrassLOD: session finished after ' + IntToStr(seq - 1) + ' job(s)');
end;

end.
