import { createContext, useContext, useState } from 'react';
import type { ReactNode } from 'react';
import type { DatasetProfile } from '../types';

export interface ResearcherUser {
  name: string;
  email: string;
  role: string;
}

interface AppState {
  fileId: string | null;
  fileName: string | null;
  profile: DatasetProfile | null;
  setDatasetInfo: (fileId: string, fileName: string, profile: DatasetProfile) => void;
  clearDatasetInfo: () => void;
  user: ResearcherUser | null;
  signIn: (user: ResearcherUser) => void;
  signOut: () => void;
}

const AUTH_STORAGE_KEY = 'dq_research_user';

const getInitialUser = (): ResearcherUser | null => {
  try {
    const raw = localStorage.getItem(AUTH_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as ResearcherUser) : null;
  } catch {
    return null;
  }
};

const AppContext = createContext<AppState | undefined>(undefined);

export const AppProvider = ({ children }: { children: ReactNode }) => {
  const [fileId, setFileId] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [user, setUser] = useState<ResearcherUser | null>(getInitialUser);

  const setDatasetInfo = (id: string, name: string, prof: DatasetProfile) => {
    setFileId(id);
    setFileName(name);
    setProfile(prof);
  };

  const clearDatasetInfo = () => {
    setFileId(null);
    setFileName(null);
    setProfile(null);
  };

  const signIn = (newUser: ResearcherUser) => {
    setUser(newUser);
    try {
      localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(newUser));
    } catch {
      // Ignore storage failures
    }
  };

  const signOut = () => {
    setUser(null);
    try {
      localStorage.removeItem(AUTH_STORAGE_KEY);
    } catch {
      // Ignore storage failures
    }
  };

  return (
    <AppContext.Provider
      value={{
        fileId,
        fileName,
        profile,
        setDatasetInfo,
        clearDatasetInfo,
        user,
        signIn,
        signOut,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useAppContext = () => {
  const context = useContext(AppContext);
  if (context === undefined) {
    throw new Error('useAppContext must be used within an AppProvider');
  }
  return context;
};
