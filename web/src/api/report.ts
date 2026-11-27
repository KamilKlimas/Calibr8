import type * as Generated from './generated'

type DeepReadonly<T> = { readonly [K in keyof T]: DeepReadonly<T[K]> }

export type Report = DeepReadonly<Generated.Report>
export type Round = DeepReadonly<Generated.Round>
export type ReportEvent = DeepReadonly<Generated.ReportEvent>
export type CurvePoint = DeepReadonly<Generated.CurvePoint>
export type Team = DeepReadonly<Generated.Team>
export type Player = DeepReadonly<Generated.Player>
export type ModelProvenance = DeepReadonly<Generated.ModelProvenance>
export type Calibration = DeepReadonly<Generated.Calibration>
export type HighlightThreshold = DeepReadonly<Generated.HighlightThreshold>
export type PendingJob = DeepReadonly<Generated.PendingJob>
export type Job = DeepReadonly<Generated.GetJobApiJobsJobIdGetResponses[200]>
export type GameModel = DeepReadonly<Generated.GameModel>
export type UploadLimit = DeepReadonly<Generated.UploadLimit>
export type RecentMatchItem = DeepReadonly<Generated.RecentMatchItem>
export type RecentMatchesRequest = DeepReadonly<
  Generated.PostRecentMatchesApiValorantRecentMatchesPostData['body']
>
export type RecentMatchesResponse = DeepReadonly<
  Generated.PostRecentMatchesApiValorantRecentMatchesPostResponses[200]
>

export type GameName = Report['game']
export type FailureKind = Extract<Job, { status: 'failed' }>['kind']
export type Routing = ModelProvenance['routing']
export type EventType = Generated.EventType
export type Side = Generated.Side
export type TeamFrame = CurvePoint['p_by_team']
